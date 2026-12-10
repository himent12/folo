//! Stage 3 (`eval`): unseen held-out PoE2 evaluation across:
//! 1. Clean `t=0` detection (`mAP@50`, F1, and per-class AP for `player/enemy/aoe_hazard/projectile/loot`),
//! 2. Open-loop `+0.5s..+2.0s` imagination PSNR/SSIM & `FuturePyramid` box forecasting vs baselines,
//! 3. Streaming low-light & 1-/2-frame blackout occlusion recovery (`TemporalDetectEngine`),
//! 4. 8-action batched Action-Conditioned Sensitivity (ACS) & offline RL/MPC scoring via
//!    `BatchedOmniRolloutEngine` + `OmniActorCritic` / `WorldValueHead`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use folo_core::{DType, Device, no_grad};
use folo_data::world::boxes::{FrameBox, load_world_boxes};
use folo_data::world::{Action, WorldDataset, open_world};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniActorCritic, OmniRolloutEngine, TemporalDetectEngine,
    extract_rl_features_from_batched_state, load_omni_actor_critic, load_omni_weights,
};
use folo_vision::boxes::Xyxy;
use folo_vision::metrics::{Evaluator, Truth};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldValueHead};
use image::{ImageBuffer, Rgb, imageops::FilterType};
use serde::Serialize;

use crate::{
    ACTION_NAMES, CONTEXT_LEN, CriticPath, DT_SEC, DatasetMetaJson, NUM_ACTIONS, NUM_CLASSES, argmax_finite,
    finite_f64, parse_arg, parse_arg_str, resolve_critic_path, serialize_finite_json_pretty,
    tactical_threat_risk, validate_known_flags, work_dir_from_args,
};

const HORIZONS: [usize; 4] = [2, 4, 6, 8];

#[derive(Clone, Serialize)]
struct HorizonMetrics {
    horizon_steps: usize,
    seconds: f64,
    omni_psnr_db: f64,
    copy_psnr_db: f64,
    omni_ssim: f64,
    copy_ssim: f64,
    fp_map50: f64,
    px_map50: f64,
    copy_map50: f64,
    lin_map50: f64,
    fp_per_class: [f64; NUM_CLASSES],
}

#[derive(Clone, Serialize)]
struct StressMetric {
    condition: String,
    stateless_map50: f64,
    temporal_map50: f64,
    delta_map50: f64,
}

#[derive(Clone, Serialize)]
struct OfflinePolicyMetric {
    name: String,
    mean_imagined_return: f64,
    mean_threat_risk: f64,
    mean_terminal_value: f64,
    safe_action_rate_pct: f64,
    plan_ms: f64,
}

#[derive(Serialize)]
struct Poe2EvalReport {
    dataset: String,
    resolution: [u32; 2],
    fps: f64,
    val_clips: usize,
    eval_windows: usize,
    model_arch: String,
    model_params: u64,
    rollout_step_ms: f64,
    rollout_fps: f64,
    batched_8act_step_ms: f64,
    clean_t0_map50: f64,
    clean_t0_f1: f64,
    clean_t0_per_class: [f64; NUM_CLASSES],
    horizons: Vec<HorizonMetrics>,
    stress_recovery: Vec<StressMetric>,
    acs_mean_l1: f64,
    acs_west_vs_east_l1: f64,
    acs_north_vs_south_l1: f64,
    acs_attack_vs_dodge_l1: f64,
    offline_policies: Vec<OfflinePolicyMetric>,
}

fn load_model_on_device(path: &Path, device: Device) -> Result<FoloOmniModel, Box<dyn std::error::Error>> {
    let (mut m, _) = load_omni_weights(path)?;
    if !device.is_cpu() {
        m.to_device(device)?;
    }
    m.eval();
    Ok(m)
}

fn fbs_to_truths(fbs: &[FrameBox], w: f32, h: f32) -> Vec<Truth> {
    fbs.iter()
        .map(|b| Truth {
            bbox: Xyxy::new(
                (b.cx - 0.5 * b.w) * w,
                (b.cy - 0.5 * b.h) * h,
                (b.cx + 0.5 * b.w) * w,
                (b.cy + 0.5 * b.h) * h,
            ),
            class: b.class_id,
        })
        .collect()
}

fn iou_xyxy(a: Xyxy, b: Xyxy) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let ua = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let ub = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    inter / (ua + ub - inter).max(1e-6)
}

fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / a.len().max(1) as f64;
    if mse <= 1e-10 { 60.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

fn ssim_u8(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().max(1) as f64;
    let ma = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - ma;
        let dy = f64::from(y) - mb;
        va += dx * dx;
        vb += dy * dy;
        cov += dx * dy;
    }
    va /= n;
    vb /= n;
    cov /= n;
    let (c1, c2) = ((0.01 * 255.0f64).powi(2), (0.03 * 255.0f64).powi(2));
    ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
}

fn l1_u8(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b.iter()).map(|(&u, &v)| (f64::from(u) - f64::from(v)).abs() / 255.0).sum::<f64>()
        / a.len().max(1) as f64
}

fn extrapolate_linear(prev: &[Detection], cur: &[Detection], step: usize, w: f32, h: f32) -> Vec<Detection> {
    let k = step as f32;
    let mut out = Vec::with_capacity(cur.len());
    for d in cur {
        let cx = 0.5 * (d.bbox.x1 + d.bbox.x2);
        let cy = 0.5 * (d.bbox.y1 + d.bbox.y2);
        let bw = d.bbox.x2 - d.bbox.x1;
        let bh = d.bbox.y2 - d.bbox.y1;
        let mut best_dx = 0.0f32;
        let mut best_dy = 0.0f32;
        let mut best_dist = w * 0.20;
        for p in prev {
            if p.class == d.class {
                let pcx = 0.5 * (p.bbox.x1 + p.bbox.x2);
                let pcy = 0.5 * (p.bbox.y1 + p.bbox.y2);
                let dist = (cx - pcx).hypot(cy - pcy);
                if dist < best_dist {
                    best_dist = dist;
                    best_dx = cx - pcx;
                    best_dy = cy - pcy;
                }
            }
        }
        let ncx = (cx + best_dx * k).clamp(0.0, w);
        let ncy = (cy + best_dy * k).clamp(0.0, h);
        out.push(Detection {
            bbox: Xyxy::new(
                (ncx - 0.5 * bw).clamp(0.0, w),
                (ncy - 0.5 * bh).clamp(0.0, h),
                (ncx + 0.5 * bw).clamp(0.0, w),
                (ncy + 0.5 * bh).clamp(0.0, h),
            ),
            score: d.score,
            class: d.class,
        });
    }
    out
}

fn darken_image(img: &Image, factor: f32) -> Image {
    let data = img.data.iter().map(|&v| (f32::from(v) * factor).round().clamp(0.0, 255.0) as u8).collect();
    Image::from_raw(img.width, img.height, data).expect("valid darkened image")
}

fn blackout_image(img: &Image) -> Image {
    Image::from_raw(img.width, img.height, vec![0u8; img.data.len()]).expect("valid blackout image")
}

fn save_upscaled_png(img: &Image, path: &Path, sz: u32) -> Result<(), Box<dyn std::error::Error>> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.data.clone()).ok_or("bad rgb buffer")?;
    let up = image::imageops::resize(&buf, sz, sz, FilterType::CatmullRom);
    up.save(path)?;
    Ok(())
}

fn dets_threat_risk(dets: &[Detection], w: f32, h: f32, hp_pct: f32) -> f64 {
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

fn score_eval_branches(
    cum_r: &[f64; NUM_ACTIONS],
    max_d: &[f64; NUM_ACTIONS],
    mean_risk: &[f64; NUM_ACTIONS],
    term_vals: &[f64],
    rew_ok: &[bool; NUM_ACTIONS],
    rl_ok: &[bool; NUM_ACTIONS],
    disc: f64,
) -> (usize, usize, [f64; NUM_ACTIONS]) {
    let mut rl_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    let mut rew_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    let mut clean_term_vals = [0.0f64; NUM_ACTIONS];
    for a in 0..NUM_ACTIONS {
        let tv = term_vals.get(a).copied().unwrap_or(0.0);
        clean_term_vals[a] = finite_f64(tv);
        if rew_ok[a] && cum_r[a].is_finite() {
            rew_scores[a] = cum_r[a];
        }
        if rl_ok[a] && tv.is_finite() {
            let s = cum_r[a] + disc * tv - 0.55 * mean_risk[a] - 1.5 * max_d[a];
            if s.is_finite() {
                rl_scores[a] = s;
            }
        }
    }
    (argmax_finite(&rl_scores), argmax_finite(&rew_scores), clean_term_vals)
}

fn eval_batched_critic(
    ac_opt: Option<&OmniActorCritic>,
    vh_opt: Option<&WorldValueHead>,
    batched: &BatchedOmniRolloutEngine<FoloOmniModel>,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let b = batched.batch_size();
    let _ng = no_grad();
    if let Some(ac) = ac_opt {
        let feats = extract_rl_features_from_batched_state(batched.omni_model(), batched.state(), None)?;
        let vals = ac
            .predict_value(feats.as_tensor())?
            .to_dtype(DType::F32)?
            .to_device(Device::Cpu)?
            .to_vec::<f32>()?;
        return Ok(vals.into_iter().map(f64::from).collect());
    }
    if let Some(vh) = vh_opt {
        let vals = vh
            .predict_value(&batched.state().context)?
            .to_dtype(DType::F32)?
            .to_device(Device::Cpu)?
            .to_vec::<f32>()?;
        return Ok(vals.into_iter().map(f64::from).collect());
    }
    Ok(vec![0.0; b])
}

pub fn run_eval(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(
        args,
        &["--work-dir", "--device", "--out-subdir", "--sample-steps", "--actor-critic", "--value-head"],
        &["--from-sim"],
    )?;

    let root = work_dir_from_args(args)?;
    let from_sim = crate::has_flag(args, "--from-sim");
    let ds_root = root.join(if from_sim { "sim_dataset" } else { "dataset" });
    let out_subdir = parse_arg_str(args, "--out-subdir")?
        .unwrap_or_else(|| if from_sim { "out_sim".to_string() } else { "out".to_string() });
    let out_dir = root.join(&out_subdir);
    let sample_steps: usize = parse_arg(args, "--sample-steps", 4)?;
    if sample_steps == 0 {
        return Err("--sample-steps must be >= 1".into());
    }
    let critic_path = resolve_critic_path(args, &out_dir)?;

    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let device = match device_str.as_str() {
        "cpu" => Device::Cpu,
        "gpu" => {
            folo_gpu::init()?;
            Device::Gpu(0)
        }
        other => return Err(format!("invalid --device `{other}` (expected `gpu` or `cpu`)").into()),
    };

    fs::create_dir_all(&out_dir)?;

    let model_path = out_dir.join("omni_poe2.folo");
    let model = load_model_on_device(&model_path, device)?;
    let [res_w, res_h] = model.config().image_size;
    let (wf, hf) = (res_w as f32, res_h as f32);
    let model_arch = format!("folo-omni-{:?}", model.config().scale).to_lowercase();
    let model_params = model.num_parameters() as u64;

    let (ac_opt, vh_opt) = match critic_path {
        CriticPath::ActorCritic(p) => (Some(load_omni_actor_critic(&p, device)?.0), None),
        CriticPath::ValueHead(p) => (None, Some(WorldValueHead::load_folo(&p, device)?)),
        CriticPath::None => (None, None),
    };

    let loaded = open_world(&ds_root)?;
    let val_ds = loaded.split(Split::Val);
    let val_boxes = load_world_boxes(&ds_root, "val")?.ok_or("missing val_boxes.json")?;
    let meta_path = root.join(if from_sim { "sim_dataset_meta.json" } else { "dataset_meta.json" });
    let meta_opt: Option<DatasetMetaJson> = meta_path
        .exists()
        .then(|| fs::read_to_string(&meta_path).ok().and_then(|s| serde_json::from_str(&s).ok()))
        .flatten();

    let num_val = val_ds.len();
    if num_val == 0 {
        return Err("validation split is empty".into());
    }
    for ep in 0..num_val {
        let ep_id = val_ds.episode_id(ep);
        let ep_len = val_ds.episode_len(ep);
        let ep_boxes = val_boxes
            .episodes
            .get(ep_id)
            .ok_or_else(|| format!("missing val boxes for episode `{ep_id}`"))?;
        if ep_boxes.len() < ep_len {
            return Err(format!(
                "val episode `{ep_id}` has {} box frames in val_boxes.json (expected >= {ep_len})",
                ep_boxes.len()
            )
            .into());
        }
    }
    println!(
        "=== Stage 3: Unseen PoE2 Evaluation ({num_val} clips, {model_arch}, {:.2}M @ {res_w}x{res_h}, {sample_steps} ODE steps) ===",
        model_params as f64 / 1e6
    );

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, sample_steps);
    let nms_eval = NmsConfig { conf: 0.05, iou: 0.50, max_det: 36, ..NmsConfig::default() };
    let nms_vis = NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() };

    let mut clean_eval = Evaluator::new(NUM_CLASSES);
    let (mut clean_tp, mut clean_fp, mut clean_fn) = (0usize, 0usize, 0usize);
    let mut ev_fp: Vec<Evaluator> = (0..HORIZONS.len()).map(|_| Evaluator::new(NUM_CLASSES)).collect();
    let mut ev_px: Vec<Evaluator> = (0..HORIZONS.len()).map(|_| Evaluator::new(NUM_CLASSES)).collect();
    let mut ev_cp: Vec<Evaluator> = (0..HORIZONS.len()).map(|_| Evaluator::new(NUM_CLASSES)).collect();
    let mut ev_ln: Vec<Evaluator> = (0..HORIZONS.len()).map(|_| Evaluator::new(NUM_CLASSES)).collect();
    let mut psnr_omni = vec![0.0f64; HORIZONS.len()];
    let mut psnr_copy = vec![0.0f64; HORIZONS.len()];
    let mut ssim_omni = vec![0.0f64; HORIZONS.len()];
    let mut ssim_copy = vec![0.0f64; HORIZONS.len()];
    let mut eval_windows = 0usize;
    let mut rollout_ms_sum = 0.0f64;
    let mut rollout_steps = 0usize;

    let mut engine = OmniRolloutEngine::new(model, sample_cfg, 42)?;
    let mut showcase_saved = false;

    for ep in 0..num_val {
        let ep_id = val_ds.episode_id(ep).to_string();
        let ep_len = val_ds.episode_len(ep);
        let trans = val_ds.get_transitions(ep)?;
        let ep_boxes = val_boxes.episodes.get(&ep_id).ok_or("missing val boxes")?;
        let mut frames = Vec::with_capacity(ep_len);
        for f in 0..ep_len {
            frames.push(val_ds.get_frame(ep, f)?);
        }

        let mut frame_dets = Vec::with_capacity(ep_len);
        for f in 0..ep_len {
            let dets = engine.model().detect_image(&frames[f], &nms_eval, DEFAULT_IOU_FUSION_ALPHA)?;
            if f >= 3 {
                let truths = fbs_to_truths(&ep_boxes[f], wf, hf);
                clean_eval.add_image(&dets, &truths);
                let mut used = vec![false; truths.len()];
                for d in dets.iter().filter(|d| d.score >= 0.25) {
                    let mut best = None;
                    let mut biou = 0.0f32;
                    for (gi, g) in truths.iter().enumerate() {
                        if !used[gi] && g.class == d.class {
                            let iou = iou_xyxy(d.bbox, g.bbox);
                            if iou > biou {
                                biou = iou;
                                best = Some(gi);
                            }
                        }
                    }
                    if let Some(gi) = best
                        && biou >= 0.50
                    {
                        used[gi] = true;
                        clean_tp += 1;
                    } else {
                        clean_fp += 1;
                    }
                }
                clean_fn += used.iter().filter(|&&u| !u).count();
            }
            frame_dets.push(dets);
        }

        for &start in &[4usize, 10usize] {
            if start + 8 >= ep_len {
                continue;
            }
            let ctx_slice = &frames[start + 1 - CONTEXT_LEN..=start];
            let ctx_acts: Vec<Action> = (start + 1 - CONTEXT_LEN..start)
                .map(|i| Action::Discrete(trans.actions_discrete[i]))
                .collect();
            engine.reset_frames_with_actions(ctx_slice, &ctx_acts, Some((ep * 100 + start) as u64))?;
            let prev_dets = &frame_dets[start - 1];
            let cur_dets = &frame_dets[start];
            let save_sc = !showcase_saved && start == 4;
            if save_sc {
                save_upscaled_png(&frames[start], &out_dir.join("gt_h0.png"), 256)?;
                save_upscaled_png(&frames[start], &out_dir.join("pred_h0.png"), 256)?;
            }

            for step in 1..=8usize {
                let act = Action::Discrete(trans.actions_discrete[start + step - 1]);
                let ts = Instant::now();
                let out = engine.step(&act)?;
                let pred_frame = out.frame_image()?;
                rollout_ms_sum += ts.elapsed().as_secs_f64() * 1000.0;
                rollout_steps += 1;

                if let Some(hi) = HORIZONS.iter().position(|&h| h == step) {
                    let gt_frame = &frames[start + step];
                    let truths = fbs_to_truths(&ep_boxes[start + step], wf, hf);
                    psnr_omni[hi] += psnr_u8(&pred_frame.data, &gt_frame.data);
                    psnr_copy[hi] += psnr_u8(&frames[start].data, &gt_frame.data);
                    ssim_omni[hi] += ssim_u8(&pred_frame.data, &gt_frame.data);
                    ssim_copy[hi] += ssim_u8(&frames[start].data, &gt_frame.data);

                    let fp_dets =
                        out.anticipated_detections(engine.model(), &nms_eval, DEFAULT_IOU_FUSION_ALPHA)?;
                    let px_dets =
                        engine.model().detect_image(&pred_frame, &nms_eval, DEFAULT_IOU_FUSION_ALPHA)?;
                    let lin_dets = extrapolate_linear(prev_dets, cur_dets, step, wf, hf);
                    ev_fp[hi].add_image(&fp_dets, &truths);
                    ev_px[hi].add_image(&px_dets, &truths);
                    ev_cp[hi].add_image(cur_dets, &truths);
                    ev_ln[hi].add_image(&lin_dets, &truths);

                    if save_sc {
                        save_upscaled_png(gt_frame, &out_dir.join(format!("gt_h{step}.png")), 256)?;
                        save_upscaled_png(&pred_frame, &out_dir.join(format!("pred_h{step}.png")), 256)?;
                    }
                }
            }
            if save_sc {
                showcase_saved = true;
            }
            eval_windows += 1;
        }
    }

    let clean_rep = clean_eval.compute();
    let clean_f1 = (2 * clean_tp) as f64 / (2 * clean_tp + clean_fp + clean_fn).max(1) as f64;
    let mut clean_pc = [0.0f64; NUM_CLASSES];
    for (c, slot) in clean_pc.iter_mut().enumerate() {
        *slot = clean_rep.per_class.iter().find(|r| r.class == c as u32).map_or(0.0, |r| f64::from(r.map50));
    }
    let rollout_step_ms = rollout_ms_sum / rollout_steps.max(1) as f64;
    let rollout_fps = 1000.0 / rollout_step_ms.max(1e-6);

    println!(
        "\n--- Clean Detection (t=0.0s, Unseen PoE2) ---\n  mAP@50={:.3} | F1={:.3} | Rollout={:.2}ms ({:.1} FPS)",
        clean_rep.map50, clean_f1, rollout_step_ms, rollout_fps
    );
    println!(
        "  per-class: player={:.3}, enemy={:.3}, aoe_hazard={:.3}, projectile={:.3}, loot={:.3}",
        clean_pc[0], clean_pc[1], clean_pc[2], clean_pc[3], clean_pc[4]
    );

    let mut horizons = Vec::with_capacity(HORIZONS.len());
    println!("\n--- Open-Loop PoE2 Forecasting ({eval_windows} unseen windows) ---");
    for (hi, &h) in HORIZONS.iter().enumerate() {
        let rfp = ev_fp[hi].compute();
        let rpx = ev_px[hi].compute();
        let rcp = ev_cp[hi].compute();
        let rln = ev_ln[hi].compute();
        let mut fp_pc = [0.0f64; NUM_CLASSES];
        for (c, slot) in fp_pc.iter_mut().enumerate() {
            *slot = rfp.per_class.iter().find(|r| r.class == c as u32).map_or(0.0, |r| f64::from(r.map50));
        }
        let denom = eval_windows.max(1) as f64;
        let hm = HorizonMetrics {
            horizon_steps: h,
            seconds: finite_f64(h as f64 * DT_SEC),
            omni_psnr_db: finite_f64(psnr_omni[hi] / denom),
            copy_psnr_db: finite_f64(psnr_copy[hi] / denom),
            omni_ssim: finite_f64(ssim_omni[hi] / denom),
            copy_ssim: finite_f64(ssim_copy[hi] / denom),
            fp_map50: finite_f64(f64::from(rfp.map50)),
            px_map50: finite_f64(f64::from(rpx.map50)),
            copy_map50: finite_f64(f64::from(rcp.map50)),
            lin_map50: finite_f64(f64::from(rln.map50)),
            fp_per_class: fp_pc.map(finite_f64),
        };
        println!(
            "  +{:.1}s (h={h}): PSNR {:.2} vs Copy {:.2} dB (SSIM {:.3} vs {:.3}) | mAP@50: FP={:.3}, Px={:.3}, Lin={:.3}, Copy={:.3}",
            hm.seconds,
            hm.omni_psnr_db,
            hm.copy_psnr_db,
            hm.omni_ssim,
            hm.copy_ssim,
            hm.fp_map50,
            hm.px_map50,
            hm.lin_map50,
            hm.copy_map50
        );
        horizons.push(hm);
    }

    // Temporal Occlusion & Low-Light Recovery
    println!("\n--- PoE2 Temporal Occlusion & Visual-Clutter Recovery ---");
    let mut td = TemporalDetectEngine::with_sample_config(
        load_model_on_device(&model_path, device)?,
        sample_cfg.with_deterministic_init(true),
        nms_eval,
        DEFAULT_IOU_FUSION_ALPHA,
    )?;
    let mut stress_recovery = Vec::new();
    for (cond_name, mode) in [
        ("Clean Unseen Frames", 0usize),
        ("Dark Boss Arena (15% Brightness)", 1usize),
        ("1-Frame Complete Blackout", 2usize),
        ("2-Frame Sustained Blackout", 3usize),
    ] {
        let mut ev_off = Evaluator::new(NUM_CLASSES);
        let mut ev_on = Evaluator::new(NUM_CLASSES);
        for fusion_on in [false, true] {
            td.set_use_predictive_fusion(fusion_on);
            for ep in 0..num_val {
                let ep_id = val_ds.episode_id(ep).to_string();
                let ep_len = val_ds.episode_len(ep);
                let trans = val_ds.get_transitions(ep)?;
                let ep_boxes = val_boxes.episodes.get(&ep_id).ok_or("missing val boxes")?;
                let mut frames = Vec::with_capacity(ep_len);
                for f in 0..ep_len {
                    frames.push(val_ds.get_frame(ep, f)?);
                }
                td.reset(&frames[0], (ep * 17) as u64)?;
                for f in 1..ep_len {
                    let act = Action::Discrete(trans.actions_discrete[f - 1]);
                    let is_target = match mode {
                        0 => f >= 4,
                        1 | 2 => f == 6 || f == 12,
                        3 => f == 6 || f == 7 || f == 13 || f == 14,
                        _ => false,
                    };
                    let inp = if is_target {
                        match mode {
                            1 => darken_image(&frames[f], 0.15),
                            2 | 3 => blackout_image(&frames[f]),
                            _ => frames[f].clone(),
                        }
                    } else {
                        frames[f].clone()
                    };
                    let out = td.detect_next(&inp, Some(&act))?;
                    if is_target {
                        let truths = fbs_to_truths(&ep_boxes[f], wf, hf);
                        if fusion_on {
                            ev_on.add_image(&out.detections, &truths);
                        } else {
                            ev_off.add_image(&out.detections, &truths);
                        }
                    }
                }
            }
        }
        let m_off = finite_f64(f64::from(ev_off.compute().map50));
        let m_on = finite_f64(f64::from(ev_on.compute().map50));
        println!("  {:34} | OFF={:.3} -> ON={:.3} ({:+.3})", cond_name, m_off, m_on, m_on - m_off);
        stress_recovery.push(StressMetric {
            condition: cond_name.to_string(),
            stateless_map50: m_off,
            temporal_map50: m_on,
            delta_map50: finite_f64(m_on - m_off),
        });
    }

    // 8-Action Batched ACS & Offline RL/MPC via BatchedOmniRolloutEngine
    println!("\n--- 8-Action Batched Counterfactual ACS & Offline RL/MPC ---");
    let mut batched = BatchedOmniRolloutEngine::new(
        load_model_on_device(&model_path, device)?,
        sample_cfg.with_deterministic_init(true),
        NUM_ACTIONS,
        42,
    )?;
    let all_acts: Vec<Action> = (0..NUM_ACTIONS as u32).map(Action::Discrete).collect();
    let (mut acs_all, mut acs_we, mut acs_ns, mut acs_ad, mut acs_n) = (0.0, 0.0, 0.0, 0.0, 0usize);
    let mut batched_ms_sum = 0.0f64;
    let mut batched_steps = 0usize;
    let (mut pol_ret, mut pol_risk, mut pol_val, mut pol_ms) =
        ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
    let mut pol_safe = [0usize; 4];

    for ep in 0..num_val {
        let ep_id = val_ds.episode_id(ep).to_string();
        let ep_len = val_ds.episode_len(ep);
        if ep_len < 10 {
            continue;
        }
        let trans = val_ds.get_transitions(ep)?;
        let mut frames = Vec::with_capacity(ep_len);
        for f in 0..ep_len {
            frames.push(val_ds.get_frame(ep, f)?);
        }
        let start = 5usize;
        let hp_raw = meta_opt
            .as_ref()
            .and_then(|m| m.val.iter().find(|c| c.clip_id == ep_id))
            .and_then(|c| c.hp_pct.get(start).copied())
            .unwrap_or(0.8);
        let hp_cur = if hp_raw.is_finite() { hp_raw.clamp(0.0, 1.0) } else { 0.8 };
        let ctx_slice = &frames[start + 1 - CONTEXT_LEN..=start];
        let ctx_acts: Vec<Action> =
            (start + 1 - CONTEXT_LEN..start).map(|i| Action::Discrete(trans.actions_discrete[i])).collect();

        let t_reset = Instant::now();
        batched.reset_broadcast(ctx_slice, &ctx_acts, Some((ep * 37 + 11) as u64))?;
        let reset_ms = t_reset.elapsed().as_secs_f64() * 1000.0;
        let mut rl_mpc_ms = reset_ms;
        let mut rew_only_ms = reset_ms;
        let mut cum_r = [0.0f64; NUM_ACTIONS];
        let mut max_d = [0.0f64; NUM_ACTIONS];
        let mut mean_risk = [0.0f64; NUM_ACTIONS];
        let mut rew_ok = [true; NUM_ACTIONS];
        let mut rl_ok = [true; NUM_ACTIONS];
        let mut disc = 1.0f64;
        let mut last_imgs = Vec::new();
        for step in 1..=4usize {
            let ts = Instant::now();
            let bstep = batched.step_batch(&all_acts)?;
            let rews = bstep.rewards()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
            let step_rew_ms = ts.elapsed().as_secs_f64() * 1000.0;
            rew_only_ms += step_rew_ms;
            rl_mpc_ms += step_rew_ms;

            let t_extra = Instant::now();
            let dones = bstep.done_probs()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
            batched_ms_sum += ts.elapsed().as_secs_f64() * 1000.0;
            batched_steps += 1;
            if rews.len() != NUM_ACTIONS || dones.len() != NUM_ACTIONS {
                return Err(format!(
                    "batched rollout returned {} rewards / {} done_probs (expected {NUM_ACTIONS})",
                    rews.len(),
                    dones.len()
                )
                .into());
            }
            let branch_dets = if let Some(ref fp) = bstep.future_pyramid {
                batched.decode_branch_detections(fp, &nms_vis, DEFAULT_IOU_FUSION_ALPHA)?
            } else {
                vec![Vec::new(); NUM_ACTIONS]
            };
            for a in 0..NUM_ACTIONS {
                let r = f64::from(rews[a]);
                if r.is_finite() {
                    cum_r[a] += disc * r;
                } else {
                    rew_ok[a] = false;
                    rl_ok[a] = false;
                }
                let d = f64::from(dones[a]);
                if d.is_finite() {
                    max_d[a] = max_d[a].max(d.clamp(0.0, 1.0));
                } else {
                    rl_ok[a] = false;
                }
                mean_risk[a] += dets_threat_risk(&branch_dets[a], wf, hf, hp_cur) / 4.0;
            }
            rl_mpc_ms += t_extra.elapsed().as_secs_f64() * 1000.0;
            disc *= 0.95;
            if step == 4 {
                last_imgs = bstep.frame_images()?;
            }
        }
        let t_crit = Instant::now();
        let term_vals = eval_batched_critic(ac_opt.as_ref(), vh_opt.as_ref(), &batched)?;
        rl_mpc_ms += t_crit.elapsed().as_secs_f64() * 1000.0;
        if term_vals.len() != NUM_ACTIONS {
            return Err(format!(
                "batched critic returned {} values (expected {NUM_ACTIONS})",
                term_vals.len()
            )
            .into());
        }

        // Pairwise ACS across all 8 counterfactual actions at +1.0s
        let (mut psum, mut pn) = (0.0, 0);
        for i in 0..NUM_ACTIONS {
            for j in (i + 1)..NUM_ACTIONS {
                psum += l1_u8(&last_imgs[i].data, &last_imgs[j].data);
                pn += 1;
            }
        }
        acs_all += psum / pn.max(1) as f64;
        acs_we += l1_u8(&last_imgs[3].data, &last_imgs[4].data);
        acs_ns += l1_u8(&last_imgs[1].data, &last_imgs[2].data);
        acs_ad += l1_u8(&last_imgs[0].data, &last_imgs[5].data);
        acs_n += 1;

        let (a_rl, a_rew, clean_term_vals) =
            score_eval_branches(&cum_r, &max_d, &mean_risk, &term_vals, &rew_ok, &rl_ok, disc);
        let chosen = [a_rl, a_rew, 0usize, (ep * 7 + 5) % NUM_ACTIONS];
        let min_risk = mean_risk.iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
        for (pi, &a) in chosen.iter().enumerate() {
            pol_ret[pi] += finite_f64(cum_r[a]);
            pol_risk[pi] += finite_f64(mean_risk[a]);
            pol_val[pi] += clean_term_vals[a];
            if min_risk.is_finite() && mean_risk[a].is_finite() && mean_risk[a] <= min_risk + 0.08 {
                pol_safe[pi] += 1;
            }
        }
        pol_ms[0] += rl_mpc_ms;
        pol_ms[1] += rew_only_ms;
    }

    let an = acs_n.max(1) as f64;
    let batched_8act_step_ms = batched_ms_sum / batched_steps.max(1) as f64;
    println!(
        "  Batched 8-Action Step: {:.2}ms | ACS L1 @ +1.0s: mean={:.4} (W/E={:.4}, N/S={:.4}, Atk/Dodge={:.4})",
        batched_8act_step_ms,
        acs_all / an,
        acs_we / an,
        acs_ns / an,
        acs_ad / an
    );
    let pol_names = [
        "FOLO-Omni RL+MPC (Critic + Threat Risk)",
        "Reward-Only Batched MPC",
        "Always Hold/Attack Baseline",
        "Random 8-Action Policy",
    ];
    let mut offline_policies = Vec::with_capacity(4);
    for pi in 0..4 {
        let pm = OfflinePolicyMetric {
            name: pol_names[pi].to_string(),
            mean_imagined_return: finite_f64(pol_ret[pi] / an),
            mean_threat_risk: finite_f64(pol_risk[pi] / an),
            mean_terminal_value: finite_f64(pol_val[pi] / an),
            safe_action_rate_pct: finite_f64(100.0 * pol_safe[pi] as f64 / an),
            plan_ms: finite_f64(pol_ms[pi] / an),
        };
        println!(
            "  {:40} | Ret={:+.3} | Risk={:.3} | V(sH)={:+.3} | Safe={:.1}% | {:.1}ms",
            pm.name,
            pm.mean_imagined_return,
            pm.mean_threat_risk,
            pm.mean_terminal_value,
            pm.safe_action_rate_pct,
            pm.plan_ms
        );
        offline_policies.push(pm);
    }

    let report = Poe2EvalReport {
        dataset: format!(
            "PoE2 ({num_val} held-out val clips, {res_w}x{res_h} @ 4 Hz, {} actions)",
            ACTION_NAMES.len()
        ),
        resolution: [res_w as u32, res_h as u32],
        fps: 4.0,
        val_clips: num_val,
        eval_windows,
        model_arch,
        model_params,
        rollout_step_ms: finite_f64(rollout_step_ms),
        rollout_fps: finite_f64(rollout_fps),
        batched_8act_step_ms: finite_f64(batched_8act_step_ms),
        clean_t0_map50: finite_f64(f64::from(clean_rep.map50)),
        clean_t0_f1: finite_f64(clean_f1),
        clean_t0_per_class: clean_pc.map(finite_f64),
        horizons,
        stress_recovery,
        acs_mean_l1: finite_f64(acs_all / an),
        acs_west_vs_east_l1: finite_f64(acs_we / an),
        acs_north_vs_south_l1: finite_f64(acs_ns / an),
        acs_attack_vs_dodge_l1: finite_f64(acs_ad / an),
        offline_policies,
    };
    let res_path = out_dir.join("results.json");
    fs::write(&res_path, serialize_finite_json_pretty(&report)?)?;
    println!("\nSaved PoE2 evaluation report -> {} ({:.1}s)", res_path.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_branch_scoring_ignores_nan_and_inf_branches() {
        let cum_r = [0.2, 0.5, 0.1, 0.3, 0.0, 0.8, 0.4, 0.2];
        let max_d = [0.0; NUM_ACTIONS];
        let mean_risk = [0.2; NUM_ACTIONS];
        let term_vals = [0.1, f64::NAN, 0.1, 0.1, f64::INFINITY, 0.4, 0.1, 0.1];
        let mut rew_ok = [true; NUM_ACTIONS];
        rew_ok[5] = false; // simulate NaN reward on branch 5
        let mut rl_ok = [true; NUM_ACTIONS];
        rl_ok[5] = false;
        let (a_rl, a_rew, clean_tv) =
            score_eval_branches(&cum_r, &max_d, &mean_risk, &term_vals, &rew_ok, &rl_ok, 0.8);
        assert_eq!(a_rl, 6, "finite branch 6 must beat NaN/Inf branches 1, 4, and invalid branch 5");
        assert_eq!(a_rew, 1, "finite reward branch 1 (0.5) must beat invalid branch 5");
        assert!(clean_tv.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dets_threat_risk_filters_non_finite_detections() {
        let dets = vec![
            Detection { bbox: Xyxy::new(f32::NAN, 10.0, 20.0, 20.0), score: 0.9, class: 2 },
            Detection { bbox: Xyxy::new(80.0, 80.0, 110.0, 110.0), score: f32::INFINITY, class: 2 },
        ];
        assert_eq!(dets_threat_risk(&dets, 192.0, 192.0, 0.5), 0.0);
    }
}
