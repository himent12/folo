//! Stage 5 (`video-infer`): run live 4 Hz `TemporalDetectEngine` + 8-branch
//! `BatchedOmniRolloutEngine` (all 8 PoE2 tactical actions evaluated in ONE batched GPU pass!) +
//! `OmniActorCritic` / `WorldValueHead` inference on held-out unseen PoE2 clips, exporting
//! `telemetry.json` and `+0.5s` / `+1.0s` imagined frames for `scripts/render_poe2_hud.py`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use folo_core::{DType, Device, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniActorCritic, TemporalDetectEngine,
    extract_rl_features_from_batched_state, load_omni_actor_critic, load_omni_weights,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldValueHead};
use image::{ImageBuffer, Rgb, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::{
    ACTION_NAMES, CLASS_NAMES, CONTEXT_LEN, NUM_ACTIONS, parse_arg_str, tactical_threat_risk,
    validate_known_flags, work_dir_from_args,
};

#[derive(Deserialize)]
struct ClipsManifest {
    video_fps: u32,
    model_hz: u32,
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

#[derive(Clone, Serialize)]
struct BoxOut {
    class_id: u32,
    class_name: String,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    score: f32,
}

#[derive(Clone, Serialize)]
struct ActionEvalOut {
    action_id: u32,
    action_name: String,
    cum_reward: f64,
    threat_risk: f64,
    max_done_prob: f64,
    terminal_value: f64,
    rl_score: f64,
}

#[derive(Clone, Serialize)]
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

#[derive(Clone, Serialize)]
struct ClipTelemetry {
    clip_id: String,
    source_id: String,
    scenario: String,
    title: String,
    video_frames: usize,
    model_ticks: usize,
    ticks: Vec<TickTelemetry>,
}

#[derive(Serialize)]
struct VideoTelemetryReport {
    video_fps: u32,
    model_hz: u32,
    model_arch: String,
    model_params: u64,
    resolution: [u32; 2],
    clips: Vec<ClipTelemetry>,
}

fn load_rgb_image(path: &Path) -> Result<Image, Box<dyn std::error::Error>> {
    let rgb = image::open(path)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_raw(w, h, rgb.into_raw())?)
}

fn dets_to_out(dets: &[Detection], w: f32, h: f32) -> Vec<BoxOut> {
    dets.iter()
        .map(|d| {
            let x1 = (d.bbox.x1 / w).clamp(0.0, 1.0);
            let y1 = (d.bbox.y1 / h).clamp(0.0, 1.0);
            let x2 = (d.bbox.x2 / w).clamp(0.0, 1.0);
            let y2 = (d.bbox.y2 / h).clamp(0.0, 1.0);
            BoxOut {
                class_id: d.class,
                class_name: CLASS_NAMES.get(d.class as usize).copied().unwrap_or("obj").to_string(),
                cx: 0.5 * (x1 + x2),
                cy: 0.5 * (y1 + y2),
                w: (x2 - x1).max(0.0),
                h: (y2 - y1).max(0.0),
                score: d.score,
            }
        })
        .collect()
}

fn dets_threat(dets: &[Detection], w: f32, h: f32, hp_pct: f32) -> f64 {
    let tuples: Vec<(u32, f32, f32, f32, f32)> = dets
        .iter()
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
    f64::from(tactical_threat_risk(&tuples, hp_pct))
}

fn save_png(img: &Image, path: &Path, sz: u32) -> Result<(), Box<dyn std::error::Error>> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.data.clone()).ok_or("bad rgb")?;
    let up = image::imageops::resize(&buf, sz, sz, FilterType::CatmullRom);
    up.save(path)?;
    Ok(())
}

fn build_callout_banner(chosen_id: u32, hp_pct: f32, cur_risk: f64, fut2: &[BoxOut]) -> String {
    let has_aoe = fut2.iter().any(|b| b.class_id == 2);
    let has_proj = fut2.iter().any(|b| b.class_id == 3);
    if hp_pct < 0.40 {
        return format!("POP LIFE FLASK — HP CRITICAL ({:.0}%)!", hp_pct * 100.0);
    }
    if chosen_id == 7 {
        return format!("POP LIFE FLASK — RECOVER LIFE ({:.0}%)", hp_pct * 100.0);
    }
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

fn load_model_device(path: &Path, device: Device) -> Result<FoloOmniModel, Box<dyn std::error::Error>> {
    let (mut m, _) = load_omni_weights(path)?;
    if !device.is_cpu() {
        m.to_device(device)?;
    }
    m.eval();
    Ok(m)
}

fn eval_batched_values(
    ac_opt: Option<&OmniActorCritic>,
    vh_opt: Option<&WorldValueHead>,
    batched: &BatchedOmniRolloutEngine<FoloOmniModel>,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let _ng = no_grad();
    if let Some(ac) = ac_opt {
        let feats = extract_rl_features_from_batched_state(batched.omni_model(), batched.state(), None)?;
        let v = ac
            .predict_value(feats.as_tensor())?
            .to_dtype(DType::F32)?
            .to_device(Device::Cpu)?
            .to_vec::<f32>()?;
        return Ok(v.into_iter().map(f64::from).collect());
    }
    if let Some(vh) = vh_opt {
        let v = vh
            .predict_value(&batched.state().context)?
            .to_dtype(DType::F32)?
            .to_device(Device::Cpu)?
            .to_vec::<f32>()?;
        return Ok(v.into_iter().map(f64::from).collect());
    }
    Ok(vec![0.0; batched.batch_size()])
}

pub fn run_video_infer(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(
        args,
        &["--work-dir", "--device", "--out-subdir", "--actor-critic", "--value-head"],
        &[],
    )?;
    let root = work_dir_from_args(args)?;
    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let device = match device_str.as_str() {
        "cpu" => Device::Cpu,
        "gpu" => {
            folo_gpu::init()?;
            Device::Gpu(0)
        }
        other => return Err(format!("invalid --device `{other}` (expected `gpu` or `cpu`)").into()),
    };

    let out_subdir = parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".to_string());
    let out_dir = root.join(&out_subdir);
    let demo_dir = root.join("video_demo");
    let imag_dir = demo_dir.join("imagined");
    fs::create_dir_all(&imag_dir)?;

    let manifest: ClipsManifest =
        serde_json::from_str(&fs::read_to_string(demo_dir.join("clips_manifest.json"))?)?;
    if manifest.clips.is_empty() {
        return Err("clips_manifest.json contains zero clips".into());
    }

    let model_path = out_dir.join("omni_poe2.folo");
    let model_roll = load_model_device(&model_path, device)?;
    let model_td = load_model_device(&model_path, device)?;
    let [res_h, res_w] = model_roll.config().image_size;
    let (wf, hf) = (res_w as f32, res_h as f32);
    let model_arch = format!("folo-omni-{:?}", model_roll.config().scale).to_lowercase();
    let model_params = model_roll.num_parameters() as u64;

    let ac_path = parse_arg_str(args, "--actor-critic")?
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| out_dir.join("omni_actor_critic_poe2.folo"));
    let ac_opt = if ac_path.exists() { Some(load_omni_actor_critic(&ac_path, device)?.0) } else { None };

    let vh_path = parse_arg_str(args, "--value-head")?
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| out_dir.join("value_head_poe2.folo"));
    let vh_opt = if vh_path.exists() { Some(WorldValueHead::load_folo(&vh_path, device)?) } else { None };

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 4).with_deterministic_init(true);
    let nms_det = NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() };
    let nms_fut = NmsConfig { conf: 0.22, iou: 0.50, max_det: 20, ..NmsConfig::default() };

    let mut batched = BatchedOmniRolloutEngine::new(model_roll, sample_cfg, NUM_ACTIONS, 42)?;
    let mut td = TemporalDetectEngine::with_sample_config(
        model_td,
        SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true),
        nms_det,
        DEFAULT_IOU_FUSION_ALPHA,
    )?;
    td.set_use_predictive_fusion(true);
    let all_acts: Vec<Action> = (0..NUM_ACTIONS as u32).map(Action::Discrete).collect();

    println!(
        "=== Stage 5: Live PoE2 FOLO-Omni ({model_arch}, {:.2}M @ {res_w}x{res_h}) + 8-Action Batched Rollout on {} unseen clips ===",
        model_params as f64 / 1e6,
        manifest.clips.len()
    );

    let mut clip_reports = Vec::new();
    let mut global_tick = 0usize;

    for (ci, clip) in manifest.clips.iter().enumerate() {
        let mut frames_192 = Vec::with_capacity(clip.model_ticks);
        for ti in 0..clip.model_ticks {
            let p = demo_dir.join("model_192").join(&clip.clip_id).join(format!("t{ti:03}.png"));
            frames_192.push(load_rgb_image(&p)?);
        }

        let mut ticks_out = Vec::with_capacity(clip.model_ticks);
        for ti in 0..clip.model_ticks {
            let hp_pct = clip.hp_4hz.get(ti).copied().unwrap_or(0.85);
            let mana_pct = clip.mana_4hz.get(ti).copied().unwrap_or(0.80);

            let td_start = Instant::now();
            let td_out = if ti == 0 {
                td.reset(&frames_192[0], (ci * 100 + 7) as u64)?
            } else {
                let prev_a = Action::Discrete(clip.actions_4hz[ti - 1].min((NUM_ACTIONS - 1) as u32));
                td.detect_next(&frames_192[ti], Some(&prev_a))?
            };
            let detect_ms = td_start.elapsed().as_secs_f64() * 1000.0;
            let cur_risk = dets_threat(&td_out.detections, wf, hf, hp_pct);

            // Strictly causal context: observed frames [ctx_start..=ti] and completed transitions [ctx_start..ti].
            let ctx_start = ti.saturating_sub(CONTEXT_LEN - 1);
            let ctx_frames = &frames_192[ctx_start..=ti];
            let ctx_acts: Vec<Action> = (ctx_start..ti)
                .map(|idx| Action::Discrete(clip.actions_4hz[idx].min((NUM_ACTIONS - 1) as u32)))
                .collect();

            let plan_start = Instant::now();
            batched.reset_broadcast(ctx_frames, &ctx_acts, Some((ci * 1000 + ti) as u64))?;
            let mut cum_r = [0.0f64; NUM_ACTIONS];
            let mut max_d = [0.0f64; NUM_ACTIONS];
            let mut mean_risk = [0.0f64; NUM_ACTIONS];
            let mut disc = 1.0f64;
            let mut step_ms_acc = 0.0f64;
            let mut h2_imgs = Vec::new();
            let mut h4_imgs = Vec::new();
            let mut h2_dets = vec![Vec::new(); NUM_ACTIONS];
            let mut h4_dets = vec![Vec::new(); NUM_ACTIONS];

            for step in 1..=4usize {
                let ts = Instant::now();
                let bstep = batched.step_batch(&all_acts)?;
                let rews = bstep.rewards()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
                let dones = bstep.done_probs()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
                step_ms_acc += ts.elapsed().as_secs_f64() * 1000.0;
                let dets_all = if let Some(ref fp) = bstep.future_pyramid {
                    batched.decode_branch_detections(fp, &nms_fut, DEFAULT_IOU_FUSION_ALPHA)?
                } else {
                    vec![Vec::new(); NUM_ACTIONS]
                };
                for a in 0..NUM_ACTIONS {
                    cum_r[a] += disc * f64::from(rews[a]);
                    max_d[a] = max_d[a].max(f64::from(dones[a]));
                    mean_risk[a] += dets_threat(&dets_all[a], wf, hf, hp_pct) / 4.0;
                }
                disc *= 0.95;
                if step == 2 {
                    h2_imgs = bstep.frame_images()?;
                    h2_dets = dets_all;
                } else if step == 4 {
                    h4_imgs = bstep.frame_images()?;
                    h4_dets = dets_all;
                }
            }
            let term_vals = eval_batched_values(ac_opt.as_ref(), vh_opt.as_ref(), &batched)?;
            let plan_ms = plan_start.elapsed().as_secs_f64() * 1000.0;

            let mut branches = Vec::with_capacity(NUM_ACTIONS);
            for a in 0..NUM_ACTIONS {
                // Counteract offline-RL selection bias on Life Flask (observed only on healing ticks):
                // boost when HP is depleted, and gate/penalize wasteful flasks when HP is healthy.
                let flask_gate = if a == 7 {
                    if hp_pct < 0.45 {
                        1.10 * f64::from(0.50 - hp_pct)
                    } else if hp_pct < 0.68 {
                        0.0
                    } else if hp_pct < 0.82 {
                        -0.65
                    } else {
                        -1.35
                    }
                } else {
                    0.0
                };
                let rl_score =
                    cum_r[a] + disc * term_vals[a] - 0.55 * mean_risk[a] - 1.5 * max_d[a] + flask_gate;
                branches.push(ActionEvalOut {
                    action_id: a as u32,
                    action_name: ACTION_NAMES[a].to_string(),
                    cum_reward: cum_r[a],
                    threat_risk: mean_risk[a],
                    max_done_prob: max_d[a],
                    terminal_value: term_vals[a],
                    rl_score,
                });
            }
            let best_idx = (0..NUM_ACTIONS)
                .max_by(|&i, &j| branches[i].rl_score.total_cmp(&branches[j].rl_score))
                .unwrap();

            let h2_name = format!("{}_t{ti:02}_h2.png", clip.clip_id);
            let h4_name = format!("{}_t{ti:02}_h4.png", clip.clip_id);
            save_png(&h2_imgs[best_idx], &imag_dir.join(&h2_name), 256)?;
            save_png(&h4_imgs[best_idx], &imag_dir.join(&h4_name), 256)?;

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
                clip_time_s: ti as f64 / manifest.model_hz as f64,
                global_time_s: global_tick as f64 / manifest.model_hz as f64,
                hp_pct,
                mana_pct,
                observed_action: obs_act,
                observed_flow_speed: obs_spd,
                detect_ms,
                plan_ms,
                batched_step_ms: step_ms_acc / 4.0,
                cur_threat_risk: cur_risk,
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
        resolution: [res_w as u32, res_h as u32],
        clips: clip_reports,
    };
    let tel_path = demo_dir.join("telemetry.json");
    fs::write(&tel_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "\nSaved live PoE2 HUD telemetry ({global_tick} ticks) -> {} in {:.1}s",
        tel_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
