mod metrics;
mod rl_mpc;

use std::fs;
use std::time::Instant;

use folo_core::Device;
use folo_data::Split;
use folo_data::world::boxes::load_world_boxes;
use folo_data::world::{Action, WorldDataset, open_world};
use folo_nn::Module;
use folo_omni::OmniRolloutEngine;
use folo_vision::metrics::Evaluator;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::Detection;
use folo_world::{OdeSolver, SampleConfig, WorldValueHead};

use crate::{
    ACTION_NAMES, CLASS_NAMES, CONTEXT_LEN, DT_SEC, DatasetMetaJson, IMG_SIZE, NUM_CLASSES, parse_arg,
    parse_arg_str, validate_known_flags, work_dir_from_args,
};

use self::metrics::{
    HORIZONS, HorizonComparison, MethodAccum, RealVideoEvalReport, ShowcaseStep, dets_to_box_json, eval_nms,
    extrapolate_linear_velocity, fbs_to_box_json, fbs_to_truths, iou_xyxy, load_model_on_device, psnr_u8,
    save_upscaled_png, ssim_u8,
};
use self::rl_mpc::{run_acs_and_rl_mpc, run_stress_recovery};

pub fn run_eval(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(
        args,
        &["--work-dir", "--device", "--out-subdir", "--sample-steps", "--value-head"],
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

    let ds_root = root.join("dataset");
    let out_subdir = parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".to_string());
    let out_dir = root.join(&out_subdir);
    fs::create_dir_all(&out_dir)?;

    let sample_steps: usize = parse_arg(args, "--sample-steps", 4)?;
    if sample_steps == 0 {
        return Err("--sample-steps must be >= 1".into());
    }

    let meta: DatasetMetaJson = serde_json::from_str(&fs::read_to_string(root.join("dataset_meta.json"))?)?;
    let model_path = out_dir.join("omni_real_dashcam.folo");
    let vh_path = parse_arg_str(args, "--value-head")?
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| out_dir.join("value_head_real_dashcam.folo"));

    let (model, _) = load_model_on_device(&model_path, device)?;
    let vh = WorldValueHead::load_folo(&vh_path, device)?;
    let expected_vh_ch = model.config().latent_channels * model.config().context_len;
    if vh.config().in_channels != expected_vh_ch {
        return Err(format!(
            "incompatible --value-head `{}`: expected in_channels={expected_vh_ch} (latent_channels={} * context_len={}), got {}",
            vh_path.display(),
            model.config().latent_channels,
            model.config().context_len,
            vh.config().in_channels
        )
        .into());
    }
    let model_arch = format!("folo-omni-{:?}", model.config().scale).to_lowercase();
    let model_params = model.num_parameters() as u64;
    println!(
        "=== Stage 3: Evaluation on {} UNSEEN Real Dashcam Clips ({}, {:.2}M params @ {}x{}, {} ODE steps) ===",
        meta.val.len(),
        model_arch,
        model_params as f64 / 1e6,
        IMG_SIZE,
        IMG_SIZE,
        sample_steps
    );

    let loaded = open_world(&ds_root)?;
    let val_ds = loaded.split(Split::Val);
    let val_boxes = load_world_boxes(&ds_root, "val")?.ok_or("missing val_boxes.json")?;
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, sample_steps);
    let nms_eval = eval_nms(0.05);
    let nms_vis = eval_nms(0.28);

    let mut clean_eval = Evaluator::new(NUM_CLASSES);
    let (mut clean_tp, mut clean_fp, mut clean_fn) = (0usize, 0usize, 0usize);
    let mut acc_fp: Vec<MethodAccum> = (0..HORIZONS.len()).map(|_| MethodAccum::new()).collect();
    let mut acc_px: Vec<MethodAccum> = (0..HORIZONS.len()).map(|_| MethodAccum::new()).collect();
    let mut acc_copy: Vec<MethodAccum> = (0..HORIZONS.len()).map(|_| MethodAccum::new()).collect();
    let mut acc_lin: Vec<MethodAccum> = (0..HORIZONS.len()).map(|_| MethodAccum::new()).collect();
    let mut psnr_omni = vec![0.0f64; HORIZONS.len()];
    let mut psnr_copy = vec![0.0f64; HORIZONS.len()];
    let mut ssim_omni = vec![0.0f64; HORIZONS.len()];
    let mut ssim_copy = vec![0.0f64; HORIZONS.len()];
    let mut eval_windows = 0usize;
    let mut rollout_ms_sum = 0.0f64;
    let mut rollout_step_count = 0usize;

    let mut engine = OmniRolloutEngine::new(model, sample_cfg, 42)?;
    let mut best_showcase_score = -1.0f64;
    let mut best_showcase_ep = 0usize;
    let mut best_showcase_start = 4usize;

    let num_val = val_ds.len();
    if num_val == 0 {
        return Err("validation split is empty — nothing to evaluate".into());
    }
    for ep in 0..num_val {
        let ep_id = val_ds.episode_id(ep).to_string();
        let ep_len = val_ds.episode_len(ep);
        let trans = val_ds.get_transitions(ep)?;
        let ep_boxes = val_boxes.episodes.get(&ep_id).ok_or("missing val boxes")?;
        let mut frames = Vec::with_capacity(ep_len);
        for f in 0..ep_len {
            frames.push(val_ds.get_frame(ep, f)?);
        }

        let mut frame_dets: Vec<Vec<Detection>> = Vec::with_capacity(ep_len);
        for f in 0..ep_len {
            let dets = engine.model().detect_image(&frames[f], &nms_eval, DEFAULT_IOU_FUSION_ALPHA)?;
            if f >= 3 {
                let truths = fbs_to_truths(&ep_boxes[f]);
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

            let mut classes_seen = [false; 3];
            let mut box_total = 0usize;
            for h in 0..=8 {
                for b in &ep_boxes[start + h] {
                    if (b.class_id as usize) < 3 {
                        classes_seen[b.class_id as usize] = true;
                        box_total += 1;
                    }
                }
            }
            let frame_motion = 100.0 - psnr_u8(&frames[start].data, &frames[start + 8].data);
            let n_cls = classes_seen.iter().filter(|&&x| x).count();
            let rich_score =
                (n_cls as f64) * 30.0 + (box_total as f64).min(45.0) + frame_motion.clamp(0.0, 25.0);
            if rich_score > best_showcase_score {
                best_showcase_score = rich_score;
                best_showcase_ep = ep;
                best_showcase_start = start;
            }

            for step in 1..=8usize {
                let act = Action::Discrete(trans.actions_discrete[start + step - 1]);
                let ts = Instant::now();
                let out = engine.step(&act)?;
                // Synchronize GPU execution via frame readback so rollout latency reflects
                // completed work rather than async queue submission.
                let pred_frame = out.frame_image()?;
                rollout_ms_sum += ts.elapsed().as_secs_f64() * 1000.0;
                rollout_step_count += 1;

                if let Some(hi) = HORIZONS.iter().position(|&h| h == step) {
                    let gt_frame = &frames[start + step];
                    let gt_b = &ep_boxes[start + step];

                    psnr_omni[hi] += psnr_u8(&pred_frame.data, &gt_frame.data);
                    psnr_copy[hi] += psnr_u8(&frames[start].data, &gt_frame.data);
                    ssim_omni[hi] += ssim_u8(&pred_frame.data, &gt_frame.data);
                    ssim_copy[hi] += ssim_u8(&frames[start].data, &gt_frame.data);

                    let fp_dets =
                        out.anticipated_detections(engine.model(), &nms_eval, DEFAULT_IOU_FUSION_ALPHA)?;
                    acc_fp[hi].add(&fp_dets, gt_b);
                    let px_dets =
                        engine.model().detect_image(&pred_frame, &nms_eval, DEFAULT_IOU_FUSION_ALPHA)?;
                    acc_px[hi].add(&px_dets, gt_b);
                    acc_copy[hi].add(cur_dets, gt_b);
                    let lin_dets = extrapolate_linear_velocity(prev_dets, cur_dets, step);
                    acc_lin[hi].add(&lin_dets, gt_b);
                }
            }
            eval_windows += 1;
        }
    }

    if eval_windows == 0 {
        return Err("no validation clips had >= 13 frames required for +2.0s forecasting evaluation".into());
    }

    let clean_rep = clean_eval.compute();
    let clean_f1 = (2 * clean_tp) as f64 / (2 * clean_tp + clean_fp + clean_fn).max(1) as f64;
    let mut clean_per_cls = [0.0f64; 3];
    for (c, slot) in clean_per_cls.iter_mut().enumerate() {
        *slot =
            clean_rep.per_class.iter().find(|r| r.class == c as u32).map(|r| r.map50 as f64).unwrap_or(0.0);
    }
    let rollout_step_ms = rollout_ms_sum / rollout_step_count.max(1) as f64;
    let rollout_fps = 1000.0 / rollout_step_ms.max(1e-6);

    println!(
        "\n--- Clean Detection (t=0.0s, Unseen Real Streets) ---\n  mAP@50 = {:.3} | F1 = {:.3} | vehicle={:.3}, cyclist={:.3}, pedestrian={:.3} | Rollout = {:.2} ms/step ({:.1} FPS)",
        clean_rep.map50,
        clean_f1,
        clean_per_cls[0],
        clean_per_cls[1],
        clean_per_cls[2],
        rollout_step_ms,
        rollout_fps
    );

    let mut horizons = Vec::with_capacity(HORIZONS.len());
    println!("\n--- Open-Loop Real-Video Forecasting ({eval_windows} unseen windows) ---");
    for (hi, &h) in HORIZONS.iter().enumerate() {
        let m_fp = acc_fp.remove(0).finish(h);
        let m_px = acc_px.remove(0).finish(h);
        let m_cp = acc_copy.remove(0).finish(h);
        let m_ln = acc_lin.remove(0).finish(h);
        let po = psnr_omni[hi] / eval_windows.max(1) as f64;
        let pc = psnr_copy[hi] / eval_windows.max(1) as f64;
        let so = ssim_omni[hi] / eval_windows.max(1) as f64;
        let sc = ssim_copy[hi] / eval_windows.max(1) as f64;
        println!(
            "  +{:.1}s (h={}): PSNR {:.2} vs Copy {:.2} dB (SSIM {:.3} vs {:.3}) | mAP@50: Omni-FP={:.3}, Omni-Px={:.3}, Linear={:.3}, Copy={:.3} | Err%: Omni-FP={:.2}%, Linear={:.2}%, Copy={:.2}%",
            h as f64 * DT_SEC,
            h,
            po,
            pc,
            so,
            sc,
            m_fp.map50,
            m_px.map50,
            m_ln.map50,
            m_cp.map50,
            m_fp.mean_err_pct,
            m_ln.mean_err_pct,
            m_cp.mean_err_pct
        );
        for c in 0..3 {
            println!(
                "      {:10}: AP50 Omni-FP={:.3} / Omni-Px={:.3} / Lin={:.3} / Copy={:.3} (GT={})",
                CLASS_NAMES[c],
                m_fp.per_class[c].ap50,
                m_px.per_class[c].ap50,
                m_ln.per_class[c].ap50,
                m_cp.per_class[c].ap50,
                m_fp.per_class[c].total_gt
            );
        }
        horizons.push(HorizonComparison {
            horizon_steps: h,
            seconds: h as f64 * DT_SEC,
            omni_psnr_db: po,
            copy_last_psnr_db: pc,
            omni_ssim: so,
            copy_last_ssim: sc,
            omni_future_pyramid: m_fp,
            omni_pixel_reencode: m_px,
            copy_last_box: m_cp,
            linear_velocity: m_ln,
        });
    }

    let (stress_recovery, occlusion_showcase) = run_stress_recovery(
        &model_path,
        device,
        &sample_cfg,
        &nms_eval,
        val_ds,
        &val_boxes,
        &meta,
        best_showcase_ep,
        &out_dir,
    )?;

    let rl = run_acs_and_rl_mpc(&mut engine, &nms_vis, &vh, val_ds, &meta, best_showcase_ep, &out_dir)?;

    // Export showcase rollout frames
    let sc_ep = best_showcase_ep;
    let sc_start = best_showcase_start;
    let sc_ep_id = val_ds.episode_id(sc_ep).to_string();
    let sc_meta = meta
        .val
        .iter()
        .find(|m| m.clip_id == sc_ep_id)
        .or_else(|| meta.val.get(sc_ep))
        .cloned()
        .ok_or("missing showcase clip meta")?;
    let sc_trans = val_ds.get_transitions(sc_ep)?;
    let sc_boxes = val_boxes.episodes.get(&sc_ep_id).ok_or("missing showcase boxes")?;
    let mut sc_frames = Vec::new();
    for f in 0..val_ds.episode_len(sc_ep) {
        sc_frames.push(val_ds.get_frame(sc_ep, f)?);
    }
    let prev_vis_dets =
        engine.model().detect_image(&sc_frames[sc_start - 1], &nms_vis, DEFAULT_IOU_FUSION_ALPHA)?;
    let cur_vis_dets =
        engine.model().detect_image(&sc_frames[sc_start], &nms_vis, DEFAULT_IOU_FUSION_ALPHA)?;

    let mut showcase_steps = Vec::new();
    save_upscaled_png(&sc_frames[sc_start], &out_dir.join("gt_h0.png"), 256)?;
    save_upscaled_png(&sc_frames[sc_start], &out_dir.join("pred_h0.png"), 256)?;
    showcase_steps.push(ShowcaseStep {
        horizon_steps: 0,
        seconds: 0.0,
        action_taken: "Anchor (t=0.0s)".into(),
        gt_png: "gt_h0.png".into(),
        pred_png: "pred_h0.png".into(),
        psnr_db: 60.0,
        copy_psnr_db: 60.0,
        gt_boxes: fbs_to_box_json(&sc_boxes[sc_start]),
        pred_boxes: dets_to_box_json(&cur_vis_dets),
        copy_boxes: dets_to_box_json(&cur_vis_dets),
        lin_boxes: dets_to_box_json(&cur_vis_dets),
    });

    let ctx_sc = &sc_frames[sc_start + 1 - CONTEXT_LEN..=sc_start];
    let ctx_sc_acts: Vec<Action> = (sc_start + 1 - CONTEXT_LEN..sc_start)
        .map(|i| Action::Discrete(sc_trans.actions_discrete[i]))
        .collect();
    engine.reset_frames_with_actions(ctx_sc, &ctx_sc_acts, Some(2026))?;
    for step in 1..=8usize {
        let a_id = sc_trans.actions_discrete[sc_start + step - 1];
        let out = engine.step(&Action::Discrete(a_id))?;
        if HORIZONS.contains(&step) {
            let gt_f = &sc_frames[sc_start + step];
            let pr_f = out.frame_image()?;
            let gname = format!("gt_h{step}.png");
            let pname = format!("pred_h{step}.png");
            save_upscaled_png(gt_f, &out_dir.join(&gname), 256)?;
            save_upscaled_png(&pr_f, &out_dir.join(&pname), 256)?;
            let fp_d = out.anticipated_detections(engine.model(), &nms_vis, DEFAULT_IOU_FUSION_ALPHA)?;
            let ln_d = extrapolate_linear_velocity(&prev_vis_dets, &cur_vis_dets, step);
            showcase_steps.push(ShowcaseStep {
                horizon_steps: step,
                seconds: step as f64 * DT_SEC,
                action_taken: ACTION_NAMES.get(a_id as usize).copied().unwrap_or("Unknown").to_string(),
                gt_png: gname,
                pred_png: pname,
                psnr_db: psnr_u8(&pr_f.data, &gt_f.data),
                copy_psnr_db: psnr_u8(&sc_frames[sc_start].data, &gt_f.data),
                gt_boxes: fbs_to_box_json(&sc_boxes[sc_start + step]),
                pred_boxes: dets_to_box_json(&fp_d),
                copy_boxes: dets_to_box_json(&cur_vis_dets),
                lin_boxes: dets_to_box_json(&ln_d),
            });
        }
    }

    let cf_ep_id = val_ds.episode_id(rl.best_cf_ep).to_string();
    let cf_meta = meta
        .val
        .iter()
        .find(|m| m.clip_id == cf_ep_id)
        .or_else(|| meta.val.get(rl.best_cf_ep))
        .cloned()
        .unwrap_or_else(|| sc_meta.clone());

    let report = RealVideoEvalReport {
        dataset: format!(
            "vijpandaturtle/roadscapes-video ({} Train + {} Held-Out Val, 4 Hz, {}x{})",
            meta.train.len(),
            meta.val.len(),
            IMG_SIZE,
            IMG_SIZE
        ),
        resolution: [IMG_SIZE, IMG_SIZE],
        fps: 4.0,
        train_clips: meta.train.len(),
        val_clips: meta.val.len(),
        eval_windows,
        model_arch,
        model_params,
        rollout_step_ms,
        rollout_fps,
        clean_t0_map50: clean_rep.map50 as f64,
        clean_t0_f1: clean_f1,
        clean_t0_per_class: clean_per_cls,
        horizons,
        stress_recovery,
        acs_l1_divergence: rl.acs_l1,
        acs_stop_vs_accel_l1: rl.acs_sa,
        acs_left_vs_right_l1: rl.acs_lr,
        rl_policies: rl.rl_policies,
        showcase_clip_id: sc_ep_id,
        showcase_source_file: sc_meta.source_path.split('/').next_back().unwrap_or("").to_string(),
        showcase_human_action: sc_meta.human_meta.action,
        showcase_human_instruction: sc_meta.human_meta.instruction,
        showcase_steps,
        counterfactual_clip_id: cf_ep_id,
        counterfactual_source_file: cf_meta.source_path.split('/').next_back().unwrap_or("").to_string(),
        counterfactual_human_instruction: cf_meta.human_meta.instruction,
        counterfactual_base_png: "cf_base.png".to_string(),
        counterfactual_branches: rl.cf_branches,
        occlusion_showcase,
    };

    let res_path = out_dir.join("results.json");
    fs::write(&res_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "\nSaved full unseen real-video evaluation -> {} ({:.1}s)",
        res_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
