use std::fs;
use std::path::Path;
use std::time::Instant;

use folo_core::{DType, Device, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniRolloutEngine, TemporalDetectEngine, load_omni_weights};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldValueHead};
use image::{ImageBuffer, Rgb, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::{
    ACTION_NAMES, CLASS_NAMES, CONTEXT_LEN, IMG_SIZE, corridor_hazard_risk, parse_arg_str,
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
    source_file: String,
    video_frames: usize,
    model_ticks: usize,
    actions_4hz: Vec<u32>,
    speeds_4hz: Vec<f32>,
    human_meta: crate::HumanMeta,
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
    corridor_risk: f64,
    max_done_prob: f64,
    terminal_value: f64,
    rl_score: f64,
}

#[derive(Clone, Serialize)]
struct TickTelemetry {
    tick_idx: usize,
    clip_time_s: f64,
    global_time_s: f64,
    observed_ego_action: String,
    observed_ego_speed: f32,
    detect_ms: f64,
    plan_ms: f64,
    step_ms: f64,
    cur_corridor_risk: f64,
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
    action_branches: Vec<ActionEvalOut>,
}

#[derive(Clone, Serialize)]
struct ClipTelemetry {
    clip_id: String,
    source_file: String,
    video_frames: usize,
    model_ticks: usize,
    human_meta: crate::HumanMeta,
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

fn dets_to_out(dets: &[Detection]) -> Vec<BoxOut> {
    let s = IMG_SIZE as f32;
    dets.iter()
        .map(|d| {
            let x1 = (d.bbox.x1 / s).clamp(0.0, 1.0);
            let y1 = (d.bbox.y1 / s).clamp(0.0, 1.0);
            let x2 = (d.bbox.x2 / s).clamp(0.0, 1.0);
            let y2 = (d.bbox.y2 / s).clamp(0.0, 1.0);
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

fn dets_corridor_risk(dets: &[Detection]) -> f64 {
    let s = IMG_SIZE as f32;
    let tuples: Vec<(u32, f32, f32, f32, f32)> = dets
        .iter()
        .map(|b| {
            (
                b.class,
                0.5 * (b.bbox.x1 + b.bbox.x2) / s,
                0.5 * (b.bbox.y1 + b.bbox.y2) / s,
                (b.bbox.x2 - b.bbox.x1) / s,
                (b.bbox.y2 - b.bbox.y1) / s,
            )
        })
        .collect();
    corridor_hazard_risk(&tuples) as f64
}

fn save_png(img: &Image, path: &Path, sz: u32) -> Result<(), Box<dyn std::error::Error>> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.data.clone()).ok_or("bad rgb")?;
    let up = image::imageops::resize(&buf, sz, sz, FilterType::CatmullRom);
    up.save(path)?;
    Ok(())
}

fn eval_value(
    vh: &WorldValueHead,
    engine: &OmniRolloutEngine<FoloOmniModel>,
) -> Result<f64, Box<dyn std::error::Error>> {
    let _ng = no_grad();
    let v = vh
        .predict_value(&engine.state().context)?
        .to_dtype(DType::F32)?
        .to_device(Device::Cpu)?
        .to_vec::<f32>()?;
    let val = v.first().copied().ok_or("WorldValueHead::predict_value returned an empty tensor")?;
    Ok(val as f64)
}

fn load_model_device(path: &Path, device: Device) -> Result<FoloOmniModel, Box<dyn std::error::Error>> {
    let (mut m, _) = load_omni_weights(path)?;
    if !device.is_cpu() {
        m.to_device(device)?;
    }
    m.eval();
    Ok(m)
}

pub fn run_video_infer(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(args, &["--work-dir", "--device", "--out-subdir", "--value-head"], &[])?;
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
    for clip in &manifest.clips {
        if clip.model_ticks == 0 {
            return Err(format!("clip `{}` has model_ticks=0", clip.clip_id).into());
        }
        if clip.actions_4hz.len() < clip.model_ticks || clip.speeds_4hz.len() < clip.model_ticks {
            return Err(format!(
                "clip `{}` actions/speeds shorter than model_ticks={}",
                clip.clip_id, clip.model_ticks
            )
            .into());
        }
    }
    let model_path = out_dir.join("omni_real_dashcam.folo");
    let vh_path = parse_arg_str(args, "--value-head")?
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| out_dir.join("value_head_real_dashcam.folo"));

    let model_roll = load_model_device(&model_path, device)?;
    let model_td = load_model_device(&model_path, device)?;
    let vh = WorldValueHead::load_folo(&vh_path, device)?;
    let expected_vh_ch = model_roll.config().latent_channels * model_roll.config().context_len;
    if vh.config().in_channels != expected_vh_ch {
        return Err(format!(
            "incompatible --value-head `{}`: expected in_channels={expected_vh_ch}, got {}",
            vh_path.display(),
            vh.config().in_channels
        )
        .into());
    }
    let model_arch = format!("folo-omni-{:?}", model_roll.config().scale).to_lowercase();
    let model_params = model_roll.num_parameters() as u64;

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 4);
    let nms_det = NmsConfig { conf: 0.28, iou: 0.50, max_det: 24, ..NmsConfig::default() };
    let nms_fut = NmsConfig { conf: 0.25, iou: 0.50, max_det: 20, ..NmsConfig::default() };

    let mut engine = OmniRolloutEngine::new(model_roll, sample_cfg, 42)?;
    let mut td = TemporalDetectEngine::with_sample_config(
        model_td,
        SampleConfig::new(OdeSolver::Euler, 2),
        nms_det,
        DEFAULT_IOU_FUSION_ALPHA,
    )?;
    td.set_use_predictive_fusion(true);

    println!(
        "=== Running Live FOLO-Omni ({}, {:.2}M @ 192x192) + TD(lambda) ValueHead on {} unseen clips (30.0s) ===",
        model_arch,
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
            let td_start = Instant::now();
            let td_out = if ti == 0 {
                td.reset(&frames_192[0], (ci * 100 + 7) as u64)?
            } else {
                let prev_a = Action::Discrete(clip.actions_4hz[ti - 1]);
                td.detect_next(&frames_192[ti], Some(&prev_a))?
            };
            let detect_ms = td_start.elapsed().as_secs_f64() * 1000.0;
            let cur_risk = dets_corridor_risk(&td_out.detections);

            // Strictly causal context: pass only observed frames [start..=ti] and completed
            // transitions [start..ti] so early ticks pad missing history with null actions
            // rather than peeking at future frame transitions.
            let ctx_start = ti.saturating_sub(CONTEXT_LEN - 1);
            let ctx_frames = &frames_192[ctx_start..=ti];
            let ctx_acts: Vec<Action> =
                (ctx_start..ti).map(|idx| Action::Discrete(clip.actions_4hz[idx])).collect();

            let plan_start = Instant::now();
            engine.reset_frames_with_actions(ctx_frames, &ctx_acts, Some((ci * 1000 + ti) as u64))?;
            let base_state = engine.fork_state();

            let mut branches = Vec::with_capacity(5);
            let mut branch_h2_imgs = Vec::with_capacity(5);
            let mut branch_h4_imgs = Vec::with_capacity(5);
            let mut branch_h2_dets = Vec::with_capacity(5);
            let mut branch_h4_dets = Vec::with_capacity(5);
            let mut step_ms_acc = 0.0f64;

            for a_id in 0..5u32 {
                engine.restore_state(&base_state)?;
                let (mut cum_r, mut disc, mut max_d, mut mean_rsk) = (0.0, 1.0, 0.0f64, 0.0);
                let (mut h2_img, mut h4_img) = (frames_192[ti].clone(), frames_192[ti].clone());
                let (mut h2_d, mut h4_d) = (Vec::new(), Vec::new());

                for step in 1..=4usize {
                    let ts = Instant::now();
                    let out = engine.step(&Action::Discrete(a_id))?;
                    let r = out.reward().ok().flatten().unwrap_or(0.0) as f64;
                    let d = out.done_prob().ok().flatten().unwrap_or(0.0) as f64;
                    // Reward/done readback synchronizes the GPU step before stopping the timer.
                    step_ms_acc += ts.elapsed().as_secs_f64() * 1000.0;
                    let dets =
                        out.anticipated_detections(engine.model(), &nms_fut, DEFAULT_IOU_FUSION_ALPHA)?;
                    let rsk = dets_corridor_risk(&dets);
                    cum_r += disc * r;
                    disc *= 0.95;
                    max_d = max_d.max(d);
                    mean_rsk += rsk / 4.0;

                    if step == 2 {
                        h2_img = out.frame_image()?;
                        h2_d = dets;
                    } else if step == 4 {
                        h4_img = out.frame_image()?;
                        h4_d = dets;
                    }
                }
                let term_v = eval_value(&vh, &engine)?;
                let rl_score = cum_r + disc * term_v - 0.55 * mean_rsk - 1.5 * max_d;
                branches.push(ActionEvalOut {
                    action_id: a_id,
                    action_name: ACTION_NAMES[a_id as usize].to_string(),
                    cum_reward: cum_r,
                    corridor_risk: mean_rsk,
                    max_done_prob: max_d,
                    terminal_value: term_v,
                    rl_score,
                });
                branch_h2_imgs.push(h2_img);
                branch_h4_imgs.push(h4_img);
                branch_h2_dets.push(h2_d);
                branch_h4_dets.push(h4_d);
            }
            let plan_ms = plan_start.elapsed().as_secs_f64() * 1000.0;
            let best_idx =
                (0..5).max_by(|&i, &j| branches[i].rl_score.total_cmp(&branches[j].rl_score)).unwrap();

            let h2_name = format!("{}_t{ti:02}_h2.png", clip.clip_id);
            let h4_name = format!("{}_t{ti:02}_h4.png", clip.clip_id);
            save_png(&branch_h2_imgs[best_idx], &imag_dir.join(&h2_name), 256)?;
            save_png(&branch_h4_imgs[best_idx], &imag_dir.join(&h4_name), 256)?;

            let (obs_act_name, obs_spd) = if ti == 0 {
                ("N/A".to_string(), 0.0)
            } else {
                let prev_a = clip.actions_4hz[ti - 1] as usize;
                (ACTION_NAMES.get(prev_a).copied().unwrap_or("Unknown").to_string(), clip.speeds_4hz[ti - 1])
            };
            ticks_out.push(TickTelemetry {
                tick_idx: ti,
                clip_time_s: ti as f64 / manifest.model_hz as f64,
                global_time_s: global_tick as f64 / manifest.model_hz as f64,
                observed_ego_action: obs_act_name,
                observed_ego_speed: obs_spd,
                detect_ms,
                plan_ms,
                step_ms: step_ms_acc / 20.0,
                cur_corridor_risk: cur_risk,
                cur_boxes: dets_to_out(&td_out.detections),
                fut_h2_boxes: dets_to_out(&branch_h2_dets[best_idx]),
                fut_h4_boxes: dets_to_out(&branch_h4_dets[best_idx]),
                imag_h2_png: h2_name,
                imag_h4_png: h4_name,
                chosen_action_id: branches[best_idx].action_id,
                chosen_action_name: branches[best_idx].action_name.clone(),
                chosen_value: branches[best_idx].terminal_value,
                chosen_reward: branches[best_idx].cum_reward,
                chosen_done_prob: branches[best_idx].max_done_prob,
                chosen_risk: branches[best_idx].corridor_risk,
                action_branches: branches,
            });
            global_tick += 1;
        }
        println!(
            "  [{}/{}] {} ({}): {} live ticks inferred ({:.1}s elapsed)",
            ci + 1,
            manifest.clips.len(),
            clip.clip_id,
            clip.source_file,
            ticks_out.len(),
            t0.elapsed().as_secs_f64()
        );
        clip_reports.push(ClipTelemetry {
            clip_id: clip.clip_id.clone(),
            source_file: clip.source_file.clone(),
            video_frames: clip.video_frames,
            model_ticks: clip.model_ticks,
            human_meta: clip.human_meta.clone(),
            ticks: ticks_out,
        });
    }

    let report = VideoTelemetryReport {
        video_fps: manifest.video_fps,
        model_hz: manifest.model_hz,
        model_arch,
        model_params,
        resolution: [IMG_SIZE, IMG_SIZE],
        clips: clip_reports,
    };
    let tel_path = demo_dir.join("telemetry.json");
    fs::write(&tel_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "\nDone! Saved 30.0s live telemetry ({global_tick} ticks) -> {} in {:.1}s",
        tel_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
