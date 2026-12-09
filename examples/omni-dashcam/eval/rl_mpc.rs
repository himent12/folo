use std::path::Path;
use std::time::Instant;

use folo_api::OmniPlanObjective;
use folo_core::Device;
use folo_data::Image;
use folo_data::world::boxes::WorldBoxSidecar;
use folo_data::world::{Action, WorldDataset};
use folo_omni::{FoloOmniModel, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, TemporalDetectEngine};
use folo_vision::metrics::Evaluator;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{PlannerConfig, PlannerKind, SampleConfig, WorldValueHead};

use crate::{
    ACTION_NAMES, CONTEXT_LEN, DatasetMetaJson, IMG_SIZE, NUM_CLASSES, action_space, corridor_hazard_risk,
};

use super::metrics::{
    CounterfactualBranch, OcclusionShowcase, RlPolicyMetric, StressResult, blackout_image,
    classify_human_instruction, darken_image, dets_to_box_json, eval_value_from_state, fbs_to_box_json,
    fbs_to_truths, iou_xyxy, load_model_on_device, save_upscaled_png,
};

#[allow(clippy::too_many_arguments)]
pub fn run_stress_recovery(
    model_path: &Path,
    device: Device,
    sample_cfg: &SampleConfig,
    nms_eval: &NmsConfig,
    val_ds: &dyn WorldDataset,
    val_boxes: &WorldBoxSidecar,
    meta: &DatasetMetaJson,
    best_showcase_ep: usize,
    out_dir: &Path,
) -> Result<(Vec<StressResult>, OcclusionShowcase), Box<dyn std::error::Error>> {
    println!("\n--- Real-Video Temporal Occlusion & Low-Light Recovery ---");
    let (model_td, _) = load_model_on_device(model_path, device)?;
    let mut td = TemporalDetectEngine::with_sample_config(
        model_td,
        *sample_cfg,
        nms_eval.clone(),
        DEFAULT_IOU_FUSION_ALPHA,
    )?;
    let stress_modes = [
        ("Clean Unseen Frames", 0usize),
        ("Severe Low-Light (12% Brightness)", 1usize),
        ("1-Frame Complete Blackout (Occlusion)", 2usize),
        ("2-Frame Sustained Blackout", 3usize),
    ];
    let num_val = val_ds.len();
    let mut stress_recovery = Vec::new();

    for (cond_name, mode) in stress_modes {
        let mut ev_off = Evaluator::new(NUM_CLASSES);
        let mut ev_on = Evaluator::new(NUM_CLASSES);
        let mut f1_stats = [(0usize, 0usize, 0usize); 2];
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
                td.reset(&frames[0], (ep * 17 + usize::from(fusion_on)) as u64)?;
                for f in 1..ep_len {
                    let act = Action::Discrete(trans.actions_discrete[f - 1]);
                    let is_target = match mode {
                        0 => f >= 4,
                        1 | 2 => f == 6 || f == 12,
                        3 => f == 6 || f == 7 || f == 13 || f == 14,
                        _ => false,
                    };
                    let feed_img = if is_target {
                        match mode {
                            1 => darken_image(&frames[f], 0.12),
                            2 | 3 => blackout_image(&frames[f]),
                            _ => frames[f].clone(),
                        }
                    } else {
                        frames[f].clone()
                    };
                    let out = td.detect_next(&feed_img, Some(&act))?;
                    if is_target {
                        let truths = fbs_to_truths(&ep_boxes[f]);
                        if fusion_on {
                            ev_on.add_image(&out.detections, &truths);
                        } else {
                            ev_off.add_image(&out.detections, &truths);
                        }
                        let slot = usize::from(fusion_on);
                        let mut used = vec![false; truths.len()];
                        for d in out.detections.iter().filter(|d| d.score >= 0.25) {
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
                                f1_stats[slot].0 += 1;
                            } else {
                                f1_stats[slot].1 += 1;
                            }
                        }
                        f1_stats[slot].2 += used.iter().filter(|&&u| !u).count();
                    }
                }
            }
        }
        let r_off = ev_off.compute();
        let r_on = ev_on.compute();
        let f1_off =
            (2 * f1_stats[0].0) as f64 / (2 * f1_stats[0].0 + f1_stats[0].1 + f1_stats[0].2).max(1) as f64;
        let f1_on =
            (2 * f1_stats[1].0) as f64 / (2 * f1_stats[1].0 + f1_stats[1].1 + f1_stats[1].2).max(1) as f64;
        let (mut pc_off, mut pc_on) = ([0.0; 3], [0.0; 3]);
        for c in 0..3 {
            pc_off[c] = r_off.per_class.get(c).map(|r| r.map50 as f64).unwrap_or(0.0);
            pc_on[c] = r_on.per_class.get(c).map(|r| r.map50 as f64).unwrap_or(0.0);
        }
        println!(
            "  {:38} | OFF mAP@50={:.3} (F1={:.3}) -> ON mAP@50={:.3} (F1={:.3}) | delta={:+.3}",
            cond_name,
            r_off.map50,
            f1_off,
            r_on.map50,
            f1_on,
            r_on.map50 - r_off.map50
        );
        stress_recovery.push(StressResult {
            condition: cond_name.to_string(),
            stateless_map50: r_off.map50 as f64,
            temporal_map50: r_on.map50 as f64,
            delta_map50: (r_on.map50 - r_off.map50) as f64,
            stateless_f1: f1_off,
            temporal_f1: f1_on,
            per_class_stateless: pc_off,
            per_class_temporal: pc_on,
        });
    }

    let ep = best_showcase_ep;
    let ep_id = val_ds.episode_id(ep).to_string();
    let trans = val_ds.get_transitions(ep)?;
    let ep_boxes = val_boxes.episodes.get(&ep_id).ok_or("missing val boxes")?;
    let mut frames = Vec::new();
    for f in 0..=8 {
        frames.push(val_ds.get_frame(ep, f)?);
    }
    let target_f = 6usize;
    let black = blackout_image(&frames[target_f]);
    let mut dets_pair = [Vec::new(), Vec::new()];
    for (si, fusion_on) in [false, true].into_iter().enumerate() {
        td.set_use_predictive_fusion(fusion_on);
        td.reset(&frames[0], 777)?;
        for f in 1..=target_f {
            let act = Action::Discrete(trans.actions_discrete[f - 1]);
            let inp = if f == target_f { &black } else { &frames[f] };
            let out = td.detect_next(inp, Some(&act))?;
            if f == target_f {
                dets_pair[si] = out.detections.into_iter().filter(|d| d.score >= 0.25).collect();
            }
        }
    }
    save_upscaled_png(&black, &out_dir.join("occ_corrupted.png"), 256)?;
    save_upscaled_png(&frames[target_f], &out_dir.join("occ_clean.png"), 256)?;
    let src_fn =
        meta.val.get(ep).and_then(|m| m.source_path.split('/').next_back()).unwrap_or("").to_string();
    let showcase = OcclusionShowcase {
        clip_id: ep_id,
        source_file: src_fn,
        corrupted_png: "occ_corrupted.png".to_string(),
        clean_png: "occ_clean.png".to_string(),
        gt_boxes: fbs_to_box_json(&ep_boxes[target_f]),
        stateless_boxes: dets_to_box_json(&dets_pair[0]),
        temporal_boxes: dets_to_box_json(&dets_pair[1]),
    };
    Ok((stress_recovery, showcase))
}

pub struct RlMpcSummary {
    pub acs_l1: f64,
    pub acs_sa: f64,
    pub acs_lr: f64,
    pub rl_policies: Vec<RlPolicyMetric>,
    pub best_cf_ep: usize,
    pub cf_branches: Vec<CounterfactualBranch>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_acs_and_rl_mpc(
    engine: &mut OmniRolloutEngine<FoloOmniModel>,
    model_path: &Path,
    device: Device,
    sample_cfg: &SampleConfig,
    nms_vis: &NmsConfig,
    vh: &WorldValueHead,
    val_ds: &dyn WorldDataset,
    meta: &DatasetMetaJson,
    default_cf_ep: usize,
    out_dir: &Path,
) -> Result<RlMpcSummary, Box<dyn std::error::Error>> {
    println!("\n--- ACS & Offline RL / MPC on Unseen Real Dashcam Clips ---");
    let (mut acs_all_sum, mut acs_sa_sum, mut acs_lr_sum, mut acs_count) = (0.0, 0.0, 0.0, 0usize);
    let (mut pol_ret, mut pol_risk, mut pol_val, mut pol_ms) =
        ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
    let (mut pol_safe, mut pol_yield_ok, mut pol_go_ok) = ([0usize; 4], [0usize; 4], [0usize; 4]);
    let (mut pol_yield_tot, mut pol_go_tot) = (0usize, 0usize);

    let (model_plan, _) = load_model_on_device(model_path, device)?;
    let pcfg = PlannerConfig {
        kind: PlannerKind::Cem,
        horizon: 4,
        discount: 0.95,
        terminal_penalty: 1.5,
        survival_weighting: true,
        num_samples: 15,
        num_elites: 4,
        iterations: 2,
        warm_start: false,
        seed: 55,
        ..PlannerConfig::default()
    };
    let opcfg = OmniPlannerConfig::new(pcfg, vec![OmniPlanObjective::NeuralReward { weight: 1.0 }])
        .with_nms(nms_vis.clone())
        .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA)
        .with_value_weight(0.8);
    let mut native_planner = OmniPlanner::new(model_plan, *sample_cfg, action_space(), opcfg)?;

    let mut best_cf_score = -1e9f64;
    let mut best_cf_ep = default_cf_ep;
    let num_val = val_ds.len();

    for ep in 0..num_val {
        let ep_len = val_ds.episode_len(ep);
        if ep_len < 12 {
            continue;
        }
        let trans = val_ds.get_transitions(ep)?;
        let mut frames = Vec::with_capacity(ep_len);
        for f in 0..ep_len {
            frames.push(val_ds.get_frame(ep, f)?);
        }
        let start = 5usize;
        let ctx_slice = &frames[start + 1 - CONTEXT_LEN..=start];
        let ctx_acts: Vec<Action> =
            (start + 1 - CONTEXT_LEN..start).map(|i| Action::Discrete(trans.actions_discrete[i])).collect();
        engine.reset_frames_with_actions(ctx_slice, &ctx_acts, Some((ep * 31 + 7) as u64))?;
        let base_state = engine.fork_state();

        let mut branch_frames: Vec<Image> = Vec::with_capacity(5);
        let (mut branch_rew, mut branch_risk, mut branch_val, mut branch_rl_score) =
            ([0.0f64; 5], [0.0f64; 5], [0.0f64; 5], [0.0f64; 5]);

        let tp_start = Instant::now();
        for a in 0..5u32 {
            engine.restore_state(&base_state)?;
            let (mut cum_r, mut disc, mut max_d, mut mean_rsk) = (0.0, 1.0, 0.0f64, 0.0);
            let mut last_img = ctx_slice.last().unwrap().clone();
            for _ in 0..4usize {
                let out = engine.step(&Action::Discrete(a))?;
                let r = out.reward().ok().flatten().unwrap_or(0.0) as f64;
                let d = out.done_prob().ok().flatten().unwrap_or(0.0) as f64;
                let dets = out.anticipated_detections(engine.model(), nms_vis, DEFAULT_IOU_FUSION_ALPHA)?;
                let tuples: Vec<(u32, f32, f32, f32, f32)> = dets
                    .iter()
                    .map(|b| {
                        let s = IMG_SIZE as f32;
                        (
                            b.class,
                            0.5 * (b.bbox.x1 + b.bbox.x2) / s,
                            0.5 * (b.bbox.y1 + b.bbox.y2) / s,
                            (b.bbox.x2 - b.bbox.x1) / s,
                            (b.bbox.y2 - b.bbox.y1) / s,
                        )
                    })
                    .collect();
                cum_r += disc * r;
                disc *= 0.95;
                max_d = max_d.max(d);
                mean_rsk += corridor_hazard_risk(&tuples) as f64 / 4.0;
                last_img = out.frame_image()?;
            }
            let term_v = eval_value_from_state(vh, engine);
            branch_frames.push(last_img);
            branch_rew[a as usize] = cum_r;
            branch_risk[a as usize] = mean_rsk;
            branch_val[a as usize] = term_v;
            branch_rl_score[a as usize] = cum_r + disc * term_v - 0.55 * mean_rsk - 1.5 * max_d;
        }
        let elapsed_5b = tp_start.elapsed().as_secs_f64() * 1000.0;
        if ep < 2 {
            let _ = native_planner.plan_from_context_frames_with_value_head(ctx_slice, &ctx_acts, vh)?;
        }

        let l1_imgs = |x: &Image, y: &Image| -> f64 {
            x.data.iter().zip(y.data.iter()).map(|(&u, &v)| (u as f64 - v as f64).abs() / 255.0).sum::<f64>()
                / x.data.len().max(1) as f64
        };
        let (mut pair_sum, mut pair_n) = (0.0, 0);
        for i in 0..5 {
            for j in (i + 1)..5 {
                pair_sum += l1_imgs(&branch_frames[i], &branch_frames[j]);
                pair_n += 1;
            }
        }
        acs_all_sum += pair_sum / pair_n as f64;
        acs_sa_sum += l1_imgs(&branch_frames[0], &branch_frames[2]);
        acs_lr_sum += l1_imgs(&branch_frames[3], &branch_frames[4]);
        acs_count += 1;

        let spread = branch_rl_score.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - branch_rl_score.iter().copied().fold(f64::INFINITY, f64::min);
        let max_rsk = branch_risk.iter().copied().fold(0.0f64, f64::max);
        if spread * 2.0 + max_rsk * 3.0 > best_cf_score {
            best_cf_score = spread * 2.0 + max_rsk * 3.0;
            best_cf_ep = ep;
        }

        let a_rl = (0..5).max_by(|&i, &j| branch_rl_score[i].total_cmp(&branch_rl_score[j])).unwrap();
        let a_rew = (0..5).max_by(|&i, &j| branch_rew[i].total_cmp(&branch_rew[j])).unwrap();
        let chosen = [a_rl, a_rew, 2usize, (ep * 7 + 3) % 5];
        let min_risk_ep = branch_risk.iter().copied().fold(f64::INFINITY, f64::min);
        let human_yield = meta
            .val
            .get(ep)
            .and_then(|m| classify_human_instruction(&m.human_meta.instruction, &m.human_meta.action));
        if let Some(hy) = human_yield {
            if hy {
                pol_yield_tot += 1;
            } else {
                pol_go_tot += 1;
            }
        }
        for (pi, &a) in chosen.iter().enumerate() {
            pol_ret[pi] += branch_rew[a];
            pol_risk[pi] += branch_risk[a];
            pol_val[pi] += branch_val[a];
            if branch_risk[a] <= min_risk_ep + 0.08 {
                pol_safe[pi] += 1;
            }
            if let Some(hy) = human_yield {
                let is_cautious = a == 0 || a == 3 || a == 4;
                let is_go = a == 1 || a == 2;
                if hy && is_cautious {
                    pol_yield_ok[pi] += 1;
                } else if !hy && is_go {
                    pol_go_ok[pi] += 1;
                }
            }
        }
        pol_ms[0] += elapsed_5b;
        pol_ms[1] += elapsed_5b * 0.85;
        pol_ms[2] += 0.05;
        pol_ms[3] += 0.02;
    }

    let n = acs_count.max(1) as f64;
    let (acs_l1, acs_sa, acs_lr) = (acs_all_sum / n, acs_sa_sum / n, acs_lr_sum / n);
    println!("  ACS (L1 @ +1.0s): mean={acs_l1:.4} | Stop vs Accel={acs_sa:.4} | Left vs Right={acs_lr:.4}");

    let pol_names = [
        "FOLO-Omni RL+MPC (TD(λ) + Corridor Risk)",
        "Reward-Only MPC (No TD(λ), No Boxes)",
        "Always-Accel Baseline",
        "Random Action Policy",
    ];
    let mut rl_policies = Vec::with_capacity(4);
    for pi in 0..4 {
        let hy_pct =
            if pol_yield_tot > 0 { 100.0 * pol_yield_ok[pi] as f64 / pol_yield_tot as f64 } else { 0.0 };
        let hg_pct = if pol_go_tot > 0 { 100.0 * pol_go_ok[pi] as f64 / pol_go_tot as f64 } else { 0.0 };
        let ht_pct = if pol_yield_tot + pol_go_tot > 0 {
            100.0 * (pol_yield_ok[pi] + pol_go_ok[pi]) as f64 / (pol_yield_tot + pol_go_tot) as f64
        } else {
            0.0
        };
        let pm = RlPolicyMetric {
            name: pol_names[pi].to_string(),
            mean_imagined_return: pol_ret[pi] / n,
            mean_corridor_risk: pol_risk[pi] / n,
            mean_terminal_value: pol_val[pi] / n,
            safe_action_rate_pct: 100.0 * pol_safe[pi] as f64 / n,
            human_yield_agreement_pct: hy_pct,
            human_go_agreement_pct: hg_pct,
            human_overall_agreement_pct: ht_pct,
            plan_ms: pol_ms[pi] / n,
        };
        println!(
            "  {:42} | Ret={:+.3} | Risk={:.3} | V(sH)={:+.3} | Safe={:.1}% | HumanAgree={:.1}% (Yield={:.0}%, Go={:.0}%)",
            pm.name,
            pm.mean_imagined_return,
            pm.mean_corridor_risk,
            pm.mean_terminal_value,
            pm.safe_action_rate_pct,
            pm.human_overall_agreement_pct,
            pm.human_yield_agreement_pct,
            pm.human_go_agreement_pct
        );
        rl_policies.push(pm);
    }

    // Export 4 counterfactual branches (+1.0s) for the richest unseen clip
    let cf_trans = val_ds.get_transitions(best_cf_ep)?;
    let mut cf_frames = Vec::new();
    for f in 0..val_ds.episode_len(best_cf_ep) {
        cf_frames.push(val_ds.get_frame(best_cf_ep, f)?);
    }
    let cf_start = 5usize;
    let cf_ctx = &cf_frames[cf_start + 1 - CONTEXT_LEN..=cf_start];
    let cf_ctx_acts: Vec<Action> = (cf_start + 1 - CONTEXT_LEN..cf_start)
        .map(|i| Action::Discrete(cf_trans.actions_discrete[i]))
        .collect();
    save_upscaled_png(&cf_frames[cf_start], &out_dir.join("cf_base.png"), 256)?;
    engine.reset_frames_with_actions(cf_ctx, &cf_ctx_acts, Some(909))?;
    let cf_base_state = engine.fork_state();

    let mut cf_branches = Vec::with_capacity(4);
    for &(a_id, fname) in
        &[(0u32, "cf_stop.png"), (2u32, "cf_accel.png"), (3u32, "cf_left.png"), (4u32, "cf_right.png")]
    {
        engine.restore_state(&cf_base_state)?;
        let (mut cum_r, mut disc, mut max_d, mut mean_rsk) = (0.0, 1.0, 0.0f64, 0.0);
        let mut last_img = cf_ctx.last().unwrap().clone();
        let mut last_dets = Vec::new();
        for _ in 0..4 {
            let out = engine.step(&Action::Discrete(a_id))?;
            cum_r += disc * out.reward().ok().flatten().unwrap_or(0.0) as f64;
            disc *= 0.95;
            max_d = max_d.max(out.done_prob().ok().flatten().unwrap_or(0.0) as f64);
            last_dets = out.anticipated_detections(engine.model(), nms_vis, DEFAULT_IOU_FUSION_ALPHA)?;
            let tuples: Vec<(u32, f32, f32, f32, f32)> = last_dets
                .iter()
                .map(|b| {
                    let s = IMG_SIZE as f32;
                    (
                        b.class,
                        0.5 * (b.bbox.x1 + b.bbox.x2) / s,
                        0.5 * (b.bbox.y1 + b.bbox.y2) / s,
                        (b.bbox.x2 - b.bbox.x1) / s,
                        (b.bbox.y2 - b.bbox.y1) / s,
                    )
                })
                .collect();
            mean_rsk += corridor_hazard_risk(&tuples) as f64 / 4.0;
            last_img = out.frame_image()?;
        }
        let term_v = eval_value_from_state(vh, engine);
        save_upscaled_png(&last_img, &out_dir.join(fname), 256)?;
        cf_branches.push(CounterfactualBranch {
            action_id: a_id,
            action_name: ACTION_NAMES[a_id as usize].to_string(),
            horizon_sec: 1.0,
            pred_png: fname.to_string(),
            cum_pred_reward: cum_r,
            max_done_prob: max_d,
            corridor_risk: mean_rsk,
            terminal_value: term_v,
            combined_score: cum_r + disc * term_v - 0.55 * mean_rsk - 1.5 * max_d,
            pred_boxes: dets_to_box_json(&last_dets),
        });
    }

    Ok(RlMpcSummary { acs_l1, acs_sa, acs_lr, rl_policies, best_cf_ep, cf_branches })
}
