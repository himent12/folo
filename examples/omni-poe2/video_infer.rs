//! Stage 5 (`video-infer`): run live 4 Hz `TemporalDetectEngine` + 8-branch
//! `BatchedOmniRolloutEngine` (all 8 PoE2 tactical actions evaluated in ONE batched GPU pass!) +
//! `OmniActorCritic` / `WorldValueHead` inference on held-out unseen PoE2 clips, exporting
//! `telemetry.json` and `+0.5s` / `+1.0s` imagined frames for `scripts/render_poe2_hud.py`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_core::Tensor;
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FuturePyramid, TemporalDetectEngine, load_omni_actor_critic,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldValueHead};
use image::{ImageBuffer, Rgb, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::{
    ACTION_NAMES, CLASS_NAMES, CONTEXT_LEN, CriticPath, NUM_ACTIONS, argmax_finite,
    eval_batched_critic_values, finite_f32, finite_f64, has_flag, init_device, load_omni_model_on_device,
    parse_arg, parse_arg_str, precision_label, prior_mode_label, resolve_critic_path, rl_mode_label,
    serialize_finite_json_pretty, tactical_threat_risk, validate_known_flags, validate_subdir_name,
    work_dir_from_args,
};

const VIDEO_INFER_VALUE_FLAGS: &[&str] = &[
    "--work-dir",
    "--device",
    "--out-subdir",
    "--demo-subdir",
    "--sample-steps",
    "--actor-critic",
    "--value-head",
];

const VIDEO_INFER_BOOL_FLAGS: &[&str] = &["--tensor-cores", "--f16", "--full-encode-prior"];

pub(crate) fn validate_video_infer_flags(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    validate_known_flags(args, VIDEO_INFER_VALUE_FLAGS, VIDEO_INFER_BOOL_FLAGS)
}

pub(crate) fn parse_sample_steps(args: &[String]) -> Result<usize, Box<dyn std::error::Error>> {
    let steps: usize = parse_arg(args, "--sample-steps", 4)?;
    if steps == 0 {
        return Err("--sample-steps must be >= 1".into());
    }
    Ok(steps)
}

/// Resolve output and input demo paths for `--demo-subdir` and model width `res_w`:
/// writes `telemetry.json` and `imagined/` into `work_dir/<demo_subdir>`, while resolving
/// `manifest_dir` first as a single atomic unit (`work_dir/<demo_subdir>` if it contains
/// `clips_manifest.json`, else `work_dir/video_demo`). Tick frames are then resolved
/// strictly inside `manifest_dir`: first honoring `manifest_model_subdir` (when recorded as
/// `"model_frames_subdir"` in `clips_manifest.json` so re-extracting a different resolution
/// into the same directory never reads stale frames), else `model_{res_w}`, else `model_192`,
/// else any existing `model_*` directory inside `manifest_dir` sorted deterministically, else
/// `manifest_dir/model_{res_w}`.
pub(crate) fn resolve_demo_io_paths_with_hint(
    root: &Path,
    demo_subdir: &str,
    res_w: u32,
    manifest_model_subdir: Option<&str>,
) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let demo_out_dir = root.join(demo_subdir);
    let fallback_dir = root.join("video_demo");
    let manifest_dir =
        if demo_out_dir.join("clips_manifest.json").is_file() { demo_out_dir.clone() } else { fallback_dir };
    let manifest_path = manifest_dir.join("clips_manifest.json");
    let res_dir_name = format!("model_{res_w}");
    let exact_dir = manifest_dir.join(&res_dir_name);
    let legacy_dir = manifest_dir.join("model_192");
    let hinted_dir = manifest_model_subdir
        .filter(|s| validate_subdir_name("model_frames_subdir", s).is_ok())
        .map(|s| manifest_dir.join(s));
    let model_frames_dir = if let Some(hint) = hinted_dir {
        hint
    } else if exact_dir.is_dir() {
        exact_dir
    } else if legacy_dir.is_dir() {
        legacy_dir
    } else {
        let mut model_dirs: Vec<PathBuf> = fs::read_dir(&manifest_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let name = entry.file_name();
                let name_str = name.to_str()?;
                if name_str.starts_with("model_") && entry.path().is_dir() {
                    Some(entry.path())
                } else {
                    None
                }
            })
            .collect();
        model_dirs.sort();
        model_dirs.into_iter().next().unwrap_or(exact_dir)
    };
    let imag_dir = demo_out_dir.join("imagined");
    (demo_out_dir, manifest_path, model_frames_dir, imag_dir)
}

#[cfg(test)]
pub(crate) fn resolve_demo_io_paths(
    root: &Path,
    demo_subdir: &str,
    res_w: u32,
) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    resolve_demo_io_paths_with_hint(root, demo_subdir, res_w, None)
}

#[derive(Deserialize)]
struct ClipsManifest {
    video_fps: u32,
    model_hz: u32,
    #[serde(default)]
    model_frames_subdir: Option<String>,
    clips: Vec<VideoClipEntry>,
}

#[derive(Deserialize)]
struct VideoClipEntry {
    clip_id: String,
    source_id: String,
    #[serde(default)]
    scenario: String,
    #[serde(default)]
    title: String,
    video_frames: usize,
    model_ticks: usize,
    actions_4hz: Vec<u32>,
    hp_4hz: Vec<f32>,
    mana_4hz: Vec<f32>,
    #[serde(default)]
    flow_speed_4hz: Vec<f32>,
}

#[derive(Clone, Serialize, Deserialize)]
struct BoxOut {
    class_id: u32,
    class_name: String,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    score: f32,
}

#[derive(Clone, Serialize, Deserialize)]
struct ActionEvalOut {
    action_id: u32,
    action_name: String,
    cum_reward: f64,
    threat_risk: f64,
    max_done_prob: f64,
    terminal_value: f64,
    rl_score: f64,
}

#[derive(Clone, Serialize, Deserialize)]
struct TickTelemetry {
    tick_idx: usize,
    clip_time_s: f64,
    global_time_s: f64,
    hp_pct: f32,
    mana_pct: f32,
    observed_action: String,
    observed_flow_speed: f32,
    detect_ms: f64,
    plan_ms: f64,
    batched_step_ms: f64,
    cur_threat_risk: f64,
    cur_boxes: Vec<BoxOut>,
    fut_h2_boxes: Vec<BoxOut>,
    fut_h4_boxes: Vec<BoxOut>,
    imag_h2_png: String,
    imag_h4_png: String,
    chosen_action_id: u32,
    chosen_action_name: String,
    chosen_value: f64,
    chosen_reward: f64,
    chosen_done_prob: f64,
    chosen_risk: f64,
    callout_banner: String,
    action_branches: Vec<ActionEvalOut>,
}

#[derive(Clone, Serialize, Deserialize)]
struct ClipTelemetry {
    clip_id: String,
    source_id: String,
    scenario: String,
    title: String,
    video_frames: usize,
    model_ticks: usize,
    ticks: Vec<TickTelemetry>,
}

#[derive(Serialize, Deserialize)]
struct VideoTelemetryReport {
    video_fps: u32,
    model_hz: u32,
    model_arch: String,
    model_params: u64,
    resolution: [u32; 2],
    #[serde(default)]
    memory_channels: usize,
    #[serde(default)]
    precision: String,
    #[serde(default)]
    rl_mode: String,
    #[serde(default)]
    prior_mode: String,
    clips: Vec<ClipTelemetry>,
}

fn validate_clips_manifest(manifest: &ClipsManifest) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(ref hint) = manifest.model_frames_subdir {
        validate_subdir_name("model_frames_subdir", hint)?;
    }
    if manifest.model_hz == 0 {
        return Err("clips_manifest.json has model_hz=0 (expected > 0)".into());
    }
    if manifest.video_fps == 0 {
        return Err("clips_manifest.json has video_fps=0 (expected > 0)".into());
    }
    if manifest.clips.is_empty() {
        return Err("clips_manifest.json contains zero clips".into());
    }
    for clip in &manifest.clips {
        if clip.model_ticks == 0 {
            return Err(format!("clip `{}` has model_ticks=0 (expected > 0)", clip.clip_id).into());
        }
        let need_acts = clip.model_ticks.saturating_sub(1);
        if clip.actions_4hz.len() < need_acts {
            return Err(format!(
                "clip `{}` has {} actions_4hz entries (expected >= {need_acts} for {} model_ticks)",
                clip.clip_id,
                clip.actions_4hz.len(),
                clip.model_ticks
            )
            .into());
        }
        if clip.hp_4hz.iter().any(|v| !v.is_finite())
            || clip.mana_4hz.iter().any(|v| !v.is_finite())
            || clip.flow_speed_4hz.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "clip `{}` contains non-finite hp_4hz / mana_4hz / flow_speed_4hz values",
                clip.clip_id
            )
            .into());
        }
    }
    Ok(())
}

fn load_rgb_image_resized(
    path: &Path,
    target_w: u32,
    target_h: u32,
) -> Result<Image, Box<dyn std::error::Error>> {
    let rgb = image::open(path)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    if w == target_w && h == target_h {
        Ok(Image::from_raw(w, h, rgb.into_raw())?)
    } else {
        let resized = image::imageops::resize(&rgb, target_w, target_h, FilterType::CatmullRom);
        Ok(Image::from_raw(target_w, target_h, resized.into_raw())?)
    }
}

fn dets_to_out(dets: &[Detection], w: f32, h: f32) -> Vec<BoxOut> {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Vec::new();
    }
    dets.iter()
        .filter(|d| {
            d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite()
                && d.score.is_finite()
        })
        .filter_map(|d| {
            let x1 = (d.bbox.x1 / w).clamp(0.0, 1.0);
            let y1 = (d.bbox.y1 / h).clamp(0.0, 1.0);
            let x2 = (d.bbox.x2 / w).clamp(0.0, 1.0);
            let y2 = (d.bbox.y2 / h).clamp(0.0, 1.0);
            if !(x2 > x1 && y2 > y1) {
                return None;
            }
            Some(BoxOut {
                class_id: d.class,
                class_name: CLASS_NAMES.get(d.class as usize).copied().unwrap_or("obj").to_string(),
                cx: 0.5 * (x1 + x2),
                cy: 0.5 * (y1 + y2),
                w: x2 - x1,
                h: y2 - y1,
                score: finite_f32(d.score),
            })
        })
        .collect()
}

fn dets_threat(dets: &[Detection], w: f32, h: f32, hp_pct: f32) -> f64 {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let tuples: Vec<(u32, f32, f32, f32, f32)> = dets
        .iter()
        .filter(|d| {
            d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite()
                && d.score.is_finite()
        })
        .map(|d| {
            (
                d.class,
                0.5 * (d.bbox.x1 + d.bbox.x2) / w,
                0.5 * (d.bbox.y1 + d.bbox.y2) / h,
                (d.bbox.x2 - d.bbox.x1) / w,
                (d.bbox.y2 - d.bbox.y1) / h,
            )
        })
        .collect();
    finite_f64(f64::from(tactical_threat_risk(&tuples, hp_pct)))
}

fn save_png(img: &Image, path: &Path, sz: u32) -> Result<(), Box<dyn std::error::Error>> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.data.clone()).ok_or("bad rgb")?;
    let up = image::imageops::resize(&buf, sz, sz, FilterType::CatmullRom);
    up.save(path)?;
    Ok(())
}

fn build_callout_banner(chosen_id: u32, hp_pct: f32, cur_risk: f64, fut2: &[BoxOut]) -> String {
    let hp = if hp_pct.is_finite() { hp_pct.clamp(0.0, 1.0) } else { 0.85 };
    let hp_100 = hp * 100.0;
    if chosen_id == 7 {
        return if hp < 0.40 {
            format!("POP LIFE FLASK — HP CRITICAL ({hp_100:.0}%)!")
        } else {
            format!("POP LIFE FLASK — RECOVER LIFE ({hp_100:.0}%)")
        };
    }
    if hp < 0.40 {
        let act_label =
            ACTION_NAMES.get(chosen_id as usize).copied().unwrap_or("HOLD & ATTACK").to_uppercase();
        return format!("{act_label} — HP CRITICAL ({hp_100:.0}%)!");
    }
    let has_aoe = fut2.iter().any(|b| b.class_id == 2);
    let has_proj = fut2.iter().any(|b| b.class_id == 3);
    match chosen_id {
        5 if has_aoe => "DODGE ROLL — BOSS AOE SLAM IN +0.5s!".to_string(),
        5 if has_proj => "DODGE ROLL — INCOMING PROJECTILE VOLLEY!".to_string(),
        5 => "DODGE ROLL — EVADE HIGH THREAT ZONE!".to_string(),
        6 => "SKILL BURST — DPS WINDOW OPEN!".to_string(),
        1..=4 if cur_risk >= 0.65 || has_aoe => {
            format!("{} — REPOSITION OUT OF DANGER!", ACTION_NAMES[chosen_id as usize].to_uppercase())
        }
        1..=4 => format!("{} — MAINTAIN KITING ANGLE", ACTION_NAMES[chosen_id as usize].to_uppercase()),
        _ => "HOLD & ATTACK — PRESSURE TARGET".to_string(),
    }
}

fn score_video_branches(
    cum_r: &[f64; NUM_ACTIONS],
    max_d: &[f64; NUM_ACTIONS],
    mean_risk: &[f64; NUM_ACTIONS],
    term_vals: &[f64],
    branch_ok: &[bool; NUM_ACTIONS],
    disc: f64,
    hp_pct: f32,
) -> (Vec<ActionEvalOut>, usize) {
    let hp = if hp_pct.is_finite() { hp_pct.clamp(0.0, 1.0) } else { 0.85 };
    let mut branches = Vec::with_capacity(NUM_ACTIONS);
    let mut argmax_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    for a in 0..NUM_ACTIONS {
        // Counteract offline-RL selection bias on Life Flask (observed only on healing ticks):
        // boost when HP is depleted, and gate/penalize wasteful flasks when HP is healthy.
        let flask_gate = if a == 7 {
            if hp < 0.45 {
                1.10 * f64::from(0.50 - hp)
            } else if hp < 0.68 {
                0.0
            } else if hp < 0.82 {
                -0.65
            } else {
                -1.35
            }
        } else {
            0.0
        };
        let tv = term_vals.get(a).copied().unwrap_or(0.0);
        let raw_score = if branch_ok[a] && tv.is_finite() {
            cum_r[a] + disc * tv - 0.55 * mean_risk[a] - 1.5 * max_d[a] + flask_gate
        } else {
            f64::NEG_INFINITY
        };
        if raw_score.is_finite() {
            argmax_scores[a] = raw_score;
        }
        branches.push(ActionEvalOut {
            action_id: a as u32,
            action_name: ACTION_NAMES[a].to_string(),
            cum_reward: finite_f64(cum_r[a]),
            threat_risk: finite_f64(mean_risk[a]),
            max_done_prob: finite_f64(max_d[a]),
            terminal_value: finite_f64(tv),
            rl_score: finite_f64(raw_score),
        });
    }
    let best_idx = argmax_finite(&argmax_scores);
    (branches, best_idx)
}

pub fn run_video_infer(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_video_infer_flags(args)?;
    let root = work_dir_from_args(args)?;
    let out_subdir = validate_subdir_name(
        "--out-subdir",
        &parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".to_string()),
    )?;
    let out_dir = root.join(&out_subdir);
    let demo_subdir = validate_subdir_name(
        "--demo-subdir",
        &parse_arg_str(args, "--demo-subdir")?.unwrap_or_else(|| "video_demo".to_string()),
    )?;
    let sample_steps = parse_sample_steps(args)?;
    let (demo_out_dir, manifest_path, _, imag_dir) =
        resolve_demo_io_paths_with_hint(&root, &demo_subdir, 192, None);
    let tensor_cores = has_flag(args, "--tensor-cores");
    let want_f16 = has_flag(args, "--f16");
    let full_encode_prior = has_flag(args, "--full-encode-prior");
    let prior_mode =
        if full_encode_prior { BatchedPriorMode::FullEncode } else { BatchedPriorMode::FuturePyramidReuse };

    let critic_path = resolve_critic_path(args, &out_dir)?;
    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read `{}`: {e}", manifest_path.display()))?;
    let manifest: ClipsManifest = serde_json::from_str(&manifest_raw)
        .map_err(|e| format!("failed to parse `{}`: {e}", manifest_path.display()))?;
    validate_clips_manifest(&manifest)?;

    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let device = init_device(&device_str, tensor_cores)?;

    fs::create_dir_all(&imag_dir)?;

    let model_path = out_dir.join("omni_poe2.folo");
    let (model_roll, using_f16) = load_omni_model_on_device(&model_path, device, want_f16, true)?;
    let (model_td, _) = load_omni_model_on_device(&model_path, device, want_f16, false)?;
    let [res_w, res_h] = model_roll.config().image_size;
    let res_w_u32 = u32::try_from(res_w)?;
    let res_h_u32 = u32::try_from(res_h)?;
    let (wf, hf) = (res_w as f32, res_h as f32);
    if let Some(ref hint) = manifest.model_frames_subdir {
        validate_subdir_name("model_frames_subdir", hint)?;
    }
    let (_, _, model_frames_dir, _) = resolve_demo_io_paths_with_hint(
        &root,
        &demo_subdir,
        res_w_u32,
        manifest.model_frames_subdir.as_deref(),
    );
    let model_arch = format!("folo-omni-{:?}", model_roll.config().scale).to_lowercase();
    let model_params = model_roll.num_parameters() as u64;
    let memory_channels = model_roll.config().memory_channels;

    // Keep OmniActorCritic / WorldValueHead in F32 even when FoloOmniModel runs in F16 on GPU.
    let (ac_opt, vh_opt) = match critic_path {
        CriticPath::ActorCritic(p) => (Some(load_omni_actor_critic(&p, device)?.0), None),
        CriticPath::ValueHead(p) => (None, Some(WorldValueHead::load_folo(&p, device)?)),
        CriticPath::None => (None, None),
    };
    let precision = precision_label(using_f16, device);
    let rl_mode = rl_mode_label(ac_opt.as_ref(), vh_opt.as_ref());
    let prior_mode_str = prior_mode_label(prior_mode);

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, sample_steps).with_deterministic_init(true);
    let nms_det = NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() };
    let nms_fut = NmsConfig { conf: 0.22, iou: 0.50, max_det: 20, ..NmsConfig::default() };

    let mut batched =
        BatchedOmniRolloutEngine::new(model_roll, sample_cfg, NUM_ACTIONS, 42)?.with_prior_mode(prior_mode);
    let mut td = TemporalDetectEngine::with_sample_config(
        model_td,
        SampleConfig::new(OdeSolver::Euler, sample_steps.min(2)).with_deterministic_init(true),
        nms_det,
        DEFAULT_IOU_FUSION_ALPHA,
    )?;
    td.set_use_predictive_fusion(true);
    let all_acts: Vec<Action> = (0..NUM_ACTIONS as u32).map(Action::Discrete).collect();

    let mem_tag = if memory_channels > 0 { format!(", mem={memory_channels}") } else { String::new() };
    println!(
        "=== Stage 5: Live PoE2 FOLO-Omni ({model_arch}, {:.2}M @ {res_w}x{res_h}{mem_tag}, {precision}, {rl_mode}, prior={prior_mode_str}, {sample_steps} ODE steps) + 8-Action Batched Rollout on {} unseen clips (frames={}) -> {} ===",
        model_params as f64 / 1e6,
        manifest.clips.len(),
        model_frames_dir.display(),
        demo_out_dir.display()
    );

    let mut clip_reports = Vec::new();
    let mut global_tick = 0usize;

    for (ci, clip) in manifest.clips.iter().enumerate() {
        let mut frames = Vec::with_capacity(clip.model_ticks);
        for ti in 0..clip.model_ticks {
            let p = model_frames_dir.join(&clip.clip_id).join(format!("t{ti:03}.png"));
            frames.push(load_rgb_image_resized(&p, res_w_u32, res_h_u32)?);
        }

        let mut ticks_out = Vec::with_capacity(clip.model_ticks);
        for ti in 0..clip.model_ticks {
            let hp_pct = clip.hp_4hz.get(ti).copied().unwrap_or(0.85);
            let mana_pct = clip.mana_4hz.get(ti).copied().unwrap_or(0.80);

            let td_start = Instant::now();
            let td_out = if ti == 0 {
                td.reset(&frames[0], (ci * 100 + 7) as u64)?
            } else {
                let prev_a = Action::Discrete(clip.actions_4hz[ti - 1].min((NUM_ACTIONS - 1) as u32));
                td.detect_next(&frames[ti], Some(&prev_a))?
            };
            let detect_ms = td_start.elapsed().as_secs_f64() * 1000.0;
            let cur_risk = dets_threat(&td_out.detections, wf, hf, hp_pct);

            // Strictly causal context: observed frames [ctx_start..=ti] and completed transitions [ctx_start..ti].
            let ctx_start = ti.saturating_sub(CONTEXT_LEN - 1);
            let ctx_frames = &frames[ctx_start..=ti];
            let ctx_acts: Vec<Action> = (ctx_start..ti)
                .map(|idx| Action::Discrete(clip.actions_4hz[idx].min((NUM_ACTIONS - 1) as u32)))
                .collect();

            let plan_start = Instant::now();
            batched.reset_broadcast(ctx_frames, &ctx_acts, Some((ci * 1000 + ti) as u64))?;
            let mut cum_r = [0.0f64; NUM_ACTIONS];
            let mut max_d = [0.0f64; NUM_ACTIONS];
            let mut mean_risk = [0.0f64; NUM_ACTIONS];
            let mut branch_ok = [true; NUM_ACTIONS];
            let mut disc = 1.0f64;
            let mut step_ms_acc = 0.0f64;
            let mut h2_imgs = Vec::new();
            let mut h4_imgs = Vec::new();
            let mut h2_dets = vec![Vec::new(); NUM_ACTIONS];
            let mut h4_dets = vec![Vec::new(); NUM_ACTIONS];
            let mut prev_future_f3: Option<Tensor> = None;
            let mut last_future: Option<FuturePyramid> = None;

            for step in 1..=4usize {
                let ts = Instant::now();
                let bstep = batched.step_batch(&all_acts)?;
                let rews = bstep.rewards()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
                let dones = bstep.done_probs()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
                step_ms_acc += ts.elapsed().as_secs_f64() * 1000.0;
                if rews.len() != NUM_ACTIONS || dones.len() != NUM_ACTIONS {
                    return Err(format!(
                        "batched rollout returned {} rewards / {} done_probs (expected {NUM_ACTIONS})",
                        rews.len(),
                        dones.len()
                    )
                    .into());
                }
                let dets_all = if let Some(ref fp) = bstep.future_pyramid {
                    batched.decode_branch_detections(fp, &nms_fut, DEFAULT_IOU_FUSION_ALPHA)?
                } else {
                    vec![Vec::new(); NUM_ACTIONS]
                };
                for a in 0..NUM_ACTIONS {
                    let r = f64::from(rews[a]);
                    if r.is_finite() {
                        cum_r[a] += disc * r;
                    } else {
                        branch_ok[a] = false;
                    }
                    let d = f64::from(dones[a]);
                    if d.is_finite() {
                        max_d[a] = max_d[a].max(d.clamp(0.0, 1.0));
                    } else {
                        branch_ok[a] = false;
                    }
                    mean_risk[a] += dets_threat(&dets_all[a], wf, hf, hp_pct) / 4.0;
                }
                disc *= 0.95;
                prev_future_f3 = last_future.as_ref().map(|fp| fp.f3.clone());
                last_future = bstep.future_pyramid.clone();
                if step == 2 {
                    h2_imgs = bstep.frame_images()?;
                    h2_dets = dets_all;
                } else if step == 4 {
                    h4_imgs = bstep.frame_images()?;
                    h4_dets = dets_all;
                }
            }
            let term_vals = eval_batched_critic_values(
                ac_opt.as_ref(),
                vh_opt.as_ref(),
                &batched,
                last_future.as_ref(),
                prev_future_f3.as_ref(),
            )?;
            let plan_ms = plan_start.elapsed().as_secs_f64() * 1000.0;
            if term_vals.len() != NUM_ACTIONS {
                return Err(format!(
                    "batched critic returned {} values (expected {NUM_ACTIONS})",
                    term_vals.len()
                )
                .into());
            }

            let (branches, best_idx) =
                score_video_branches(&cum_r, &max_d, &mean_risk, &term_vals, &branch_ok, disc, hp_pct);

            let h2_name = format!("{}_t{ti:02}_h2.png", clip.clip_id);
            let h4_name = format!("{}_t{ti:02}_h4.png", clip.clip_id);
            let save_sz = res_w_u32.max(256);
            save_png(&h2_imgs[best_idx], &imag_dir.join(&h2_name), save_sz)?;
            save_png(&h4_imgs[best_idx], &imag_dir.join(&h4_name), save_sz)?;

            let fut2_out = dets_to_out(&h2_dets[best_idx], wf, hf);
            let fut4_out = dets_to_out(&h4_dets[best_idx], wf, hf);
            let callout = build_callout_banner(branches[best_idx].action_id, hp_pct, cur_risk, &fut2_out);

            let (obs_act, obs_spd) = if ti == 0 {
                ("N/A".to_string(), 0.0)
            } else {
                let pa = clip.actions_4hz[ti - 1] as usize;
                (
                    ACTION_NAMES.get(pa).copied().unwrap_or("Unknown").to_string(),
                    clip.flow_speed_4hz.get(ti - 1).copied().unwrap_or(0.0),
                )
            };

            ticks_out.push(TickTelemetry {
                tick_idx: ti,
                clip_time_s: finite_f64(ti as f64 / manifest.model_hz as f64),
                global_time_s: finite_f64(global_tick as f64 / manifest.model_hz as f64),
                hp_pct: finite_f32(hp_pct),
                mana_pct: finite_f32(mana_pct),
                observed_action: obs_act,
                observed_flow_speed: finite_f32(obs_spd),
                detect_ms: finite_f64(detect_ms),
                plan_ms: finite_f64(plan_ms),
                batched_step_ms: finite_f64(step_ms_acc / 4.0),
                cur_threat_risk: finite_f64(cur_risk),
                cur_boxes: dets_to_out(&td_out.detections, wf, hf),
                fut_h2_boxes: fut2_out,
                fut_h4_boxes: fut4_out,
                imag_h2_png: h2_name,
                imag_h4_png: h4_name,
                chosen_action_id: branches[best_idx].action_id,
                chosen_action_name: branches[best_idx].action_name.clone(),
                chosen_value: branches[best_idx].terminal_value,
                chosen_reward: branches[best_idx].cum_reward,
                chosen_done_prob: branches[best_idx].max_done_prob,
                chosen_risk: branches[best_idx].threat_risk,
                callout_banner: callout,
                action_branches: branches,
            });
            global_tick += 1;
        }

        println!(
            "  [{}/{}] {} ({}): {} live ticks inferred ({:.1}s elapsed)",
            ci + 1,
            manifest.clips.len(),
            clip.clip_id,
            clip.scenario,
            ticks_out.len(),
            t0.elapsed().as_secs_f64()
        );
        clip_reports.push(ClipTelemetry {
            clip_id: clip.clip_id.clone(),
            source_id: clip.source_id.clone(),
            scenario: clip.scenario.clone(),
            title: clip.title.clone(),
            video_frames: clip.video_frames,
            model_ticks: clip.model_ticks,
            ticks: ticks_out,
        });
    }

    let report = VideoTelemetryReport {
        video_fps: manifest.video_fps,
        model_hz: manifest.model_hz,
        model_arch,
        model_params,
        resolution: [res_w_u32, res_h_u32],
        memory_channels,
        precision,
        rl_mode,
        prior_mode: prior_mode_str,
        clips: clip_reports,
    };
    let tel_path = demo_out_dir.join("telemetry.json");
    fs::write(&tel_path, serialize_finite_json_pretty(&report)?)?;
    println!(
        "\nSaved live PoE2 HUD telemetry ({global_tick} ticks) -> {} in {:.1}s",
        tel_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_vision::boxes::Xyxy;

    fn sample_clip(ticks: usize, acts: Vec<u32>) -> VideoClipEntry {
        VideoClipEntry {
            clip_id: "clip_00".into(),
            source_id: "src".into(),
            scenario: "boss".into(),
            title: "t".into(),
            video_frames: ticks * 5,
            model_ticks: ticks,
            actions_4hz: acts,
            hp_4hz: vec![0.8; ticks],
            mana_4hz: vec![0.7; ticks],
            flow_speed_4hz: vec![0.1; ticks.saturating_sub(1)],
        }
    }

    #[test]
    fn validate_clips_manifest_checks_rates_ticks_and_actions() {
        let ok = ClipsManifest {
            video_fps: 20,
            model_hz: 4,
            model_frames_subdir: Some("model_256".into()),
            clips: vec![sample_clip(4, vec![0, 1, 2])],
        };
        assert!(validate_clips_manifest(&ok).is_ok());

        let bad_hint = ClipsManifest {
            video_fps: 20,
            model_hz: 4,
            model_frames_subdir: Some("../escape".into()),
            clips: vec![sample_clip(4, vec![0, 1, 2])],
        };
        assert!(validate_clips_manifest(&bad_hint).is_err());

        let zero_hz = ClipsManifest {
            video_fps: 20,
            model_hz: 0,
            model_frames_subdir: None,
            clips: vec![sample_clip(4, vec![0, 1, 2])],
        };
        assert!(validate_clips_manifest(&zero_hz).is_err());

        let zero_fps = ClipsManifest {
            video_fps: 0,
            model_hz: 4,
            model_frames_subdir: None,
            clips: vec![sample_clip(4, vec![0, 1, 2])],
        };
        assert!(validate_clips_manifest(&zero_fps).is_err());

        let zero_ticks = ClipsManifest {
            video_fps: 20,
            model_hz: 4,
            model_frames_subdir: None,
            clips: vec![sample_clip(0, vec![])],
        };
        assert!(validate_clips_manifest(&zero_ticks).is_err());

        let short_acts = ClipsManifest {
            video_fps: 20,
            model_hz: 4,
            model_frames_subdir: None,
            clips: vec![sample_clip(4, vec![0, 1])],
        };
        assert!(validate_clips_manifest(&short_acts).is_err());
    }

    #[test]
    fn callout_banner_matches_chosen_action_at_critical_hp() {
        assert_eq!(build_callout_banner(7, 0.32, 0.5, &[]), "POP LIFE FLASK — HP CRITICAL (32%)!");
        assert_eq!(build_callout_banner(5, 0.32, 0.5, &[]), "DODGE ROLL — HP CRITICAL (32%)!");
        assert_eq!(build_callout_banner(1, 0.25, 0.5, &[]), "MOVE/KITE NORTH — HP CRITICAL (25%)!");
        assert_eq!(build_callout_banner(7, 0.65, 0.2, &[]), "POP LIFE FLASK — RECOVER LIFE (65%)");
    }

    #[test]
    fn video_branch_scoring_sanitizes_nan_and_inf_for_argmax_and_json() {
        let cum_r = [0.1, 0.2, 0.3, 0.6, 0.0, 0.9, 0.2, 0.1];
        let max_d = [0.0; NUM_ACTIONS];
        let mean_risk = [0.1; NUM_ACTIONS];
        let term_vals = [0.1, f64::NAN, 0.1, 0.4, f64::INFINITY, 0.5, 0.1, 0.1];
        let mut branch_ok = [true; NUM_ACTIONS];
        branch_ok[5] = false; // non-finite rollout reward/done
        let (branches, best_idx) =
            score_video_branches(&cum_r, &max_d, &mean_risk, &term_vals, &branch_ok, 0.8, 0.85);
        assert_eq!(best_idx, 3, "finite branch 3 must win over NaN/Inf branches");
        let json = serialize_finite_json_pretty(&branches).expect("all branch floats must be finite");
        assert!(!json.contains("null"));

        let dets = vec![
            Detection { bbox: Xyxy::new(f32::NAN, 0.0, 10.0, 10.0), score: 0.9, class: 1 },
            Detection { bbox: Xyxy::new(10.0, 10.0, 30.0, 30.0), score: f32::INFINITY, class: 1 },
            Detection { bbox: Xyxy::new(20.0, 20.0, 50.0, 50.0), score: 0.75, class: 2 },
        ];
        let out = dets_to_out(&dets, 192.0, 192.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].class_id, 2);
    }

    #[test]
    fn video_infer_flags_demo_subdir_fallback_and_telemetry_metadata_serde() {
        let ok: Vec<String> = [
            "--work-dir",
            "work-omni-poe2",
            "--demo-subdir",
            "video_demo_v3",
            "--sample-steps",
            "6",
            "--tensor-cores",
            "--f16",
            "--full-encode-prior",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(validate_video_infer_flags(&ok).is_ok());
        assert_eq!(parse_sample_steps(&ok).unwrap(), 6);
        assert_eq!(parse_sample_steps(&[]).unwrap(), 4);
        assert!(parse_sample_steps(&["--sample-steps".to_string(), "0".to_string()]).is_err());
        assert!(parse_sample_steps(&["--sample-steps".to_string(), "abc".to_string()]).is_err());
        assert!(validate_video_infer_flags(&["--bogus-video-flag".to_string()]).is_err());

        let td = folo_test_support::TestDir::new("poe2-demo-subdir");
        let root = td.path();
        let base_demo = root.join("video_demo");
        fs::create_dir_all(base_demo.join("model_192")).unwrap();
        fs::write(base_demo.join("clips_manifest.json"), b"{}").unwrap();

        // 256px model falls back cleanly to video_demo/model_192 when no model_256 exists.
        let (out_dir, manifest_p, model_p, imag_p) = resolve_demo_io_paths(root, "video_demo_v3", 256);
        assert_eq!(out_dir, root.join("video_demo_v3"));
        assert_eq!(manifest_p, base_demo.join("clips_manifest.json"));
        assert_eq!(model_p, base_demo.join("model_192"));
        assert_eq!(imag_p, root.join("video_demo_v3").join("imagined"));

        // When video_demo/model_256 exists, 256px model prefers model_256 over model_192.
        fs::create_dir_all(base_demo.join("model_256")).unwrap();
        let (_, _, model_256_base, _) = resolve_demo_io_paths(root, "video_demo_v3", 256);
        assert_eq!(model_256_base, base_demo.join("model_256"));
        let (_, _, model_192_base, _) = resolve_demo_io_paths(root, "video_demo_v3", 192);
        assert_eq!(model_192_base, base_demo.join("model_192"));

        // Atomic unit test: when video_demo_v3/ has its own clips_manifest.json + model_256/ AND
        // video_demo/ has model_192/, requesting res_w = 192 MUST stay inside video_demo_v3/ and
        // resolve video_demo_v3/model_256 (NEVER crossing over to video_demo/model_192!).
        fs::create_dir_all(out_dir.join("model_256")).unwrap();
        fs::write(out_dir.join("clips_manifest.json"), b"{}").unwrap();
        let (_, manifest_own_192, model_for_192, _) = resolve_demo_io_paths(root, "video_demo_v3", 192);
        assert_eq!(manifest_own_192, out_dir.join("clips_manifest.json"));
        assert_eq!(
            model_for_192,
            out_dir.join("model_256"),
            "must resolve model frames strictly inside manifest_dir, never mixing with video_demo/model_192"
        );
        let (_, _, model_for_256, _) = resolve_demo_io_paths(root, "video_demo_v3", 256);
        assert_eq!(model_for_256, out_dir.join("model_256"));

        // If video_demo_v3/ also has model_192/, res_w=192 prefers model_192 and res_w=256 prefers model_256.
        fs::create_dir_all(out_dir.join("model_192")).unwrap();
        let (_, _, model_192_own, _) = resolve_demo_io_paths(root, "video_demo_v3", 192);
        assert_eq!(model_192_own, out_dir.join("model_192"));
        let (_, _, model_256_own, _) = resolve_demo_io_paths(root, "video_demo_v3", 256);
        assert_eq!(model_256_own, out_dir.join("model_256"));
        // And an unmatched resolution (e.g. 320) prefers manifest_dir/model_192 before other model_*.
        let (_, _, model_320_own, _) = resolve_demo_io_paths(root, "video_demo_v3", 320);
        assert_eq!(model_320_own, out_dir.join("model_192"));
        // When clips_manifest.json records `model_frames_subdir: "model_256"`, even a 192px model
        // MUST use model_256 rather than stale model_192 left behind from an earlier extraction.
        let (_, _, model_hinted_192, _) =
            resolve_demo_io_paths_with_hint(root, "video_demo_v3", 192, Some("model_256"));
        assert_eq!(model_hinted_192, out_dir.join("model_256"));

        // If custom demo_subdir has clips_manifest.json but NO model_* directory at all,
        // default strictly to manifest_dir/model_<res_w> (never falling back to video_demo).
        let empty_demo = root.join("video_demo_empty");
        fs::create_dir_all(&empty_demo).unwrap();
        fs::write(empty_demo.join("clips_manifest.json"), b"{}").unwrap();
        let (_, empty_manifest, empty_model, _) = resolve_demo_io_paths(root, "video_demo_empty", 192);
        assert_eq!(empty_manifest, empty_demo.join("clips_manifest.json"));
        assert_eq!(empty_model, empty_demo.join("model_192"));

        // Phase-1 telemetry JSON without memory_channels/precision/rl_mode/prior_mode deserializes via #[serde(default)].
        let legacy_json = r#"{
            "video_fps": 20,
            "model_hz": 4,
            "model_arch": "folo-omni-nano",
            "model_params": 10960000,
            "resolution": [192, 192],
            "clips": []
        }"#;
        let parsed: VideoTelemetryReport = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.memory_channels, 0);
        assert_eq!(parsed.precision, "");
        assert_eq!(parsed.rl_mode, "");
        assert_eq!(parsed.prior_mode, "");

        let v3_json = r#"{
            "video_fps": 20,
            "model_hz": 4,
            "model_arch": "folo-omni-medium",
            "model_params": 58000000,
            "resolution": [256, 256],
            "memory_channels": 16,
            "precision": "F16+TC",
            "rl_mode": "GeoSpatial Q-Critic (65b)",
            "prior_mode": "future_pyramid_reuse",
            "clips": []
        }"#;
        let parsed_v3: VideoTelemetryReport = serde_json::from_str(v3_json).unwrap();
        assert_eq!(parsed_v3.memory_channels, 16);
        assert_eq!(parsed_v3.resolution, [256, 256]);
    }

    #[test]
    fn load_rgb_image_resized_handles_exact_and_upscaled_dimensions() {
        let td = folo_test_support::TestDir::new("poe2-video-resize");
        let p = td.path().join("t000.png");
        let buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(192, 192, Rgb([40, 80, 120]));
        buf.save(&p).unwrap();

        let exact = load_rgb_image_resized(&p, 192, 192).unwrap();
        assert_eq!((exact.width, exact.height), (192, 192));
        assert_eq!(exact.data.len(), 192 * 192 * 3);

        let up = load_rgb_image_resized(&p, 256, 256).unwrap();
        assert_eq!((up.width, up.height), (256, 256));
        assert_eq!(up.data.len(), 256 * 256 * 3);
    }
}
