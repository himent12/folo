//! Stage 4 (`sim-eval`): closed-loop head-to-head stress-test inside the deterministic pure-Rust
//! PoE2 Boss Arena Simulator ([`crate::sim::Poe2BossArenaEnv`]).
//!
//! Compares 5 closed-loop controllers on identical deterministic boss-fight seeds:
//! 1. **Omni Imagination RL Actor** (`OmniActorCritic::select_action`, sub-ms reflex)
//! 2. **Omni Policy-Guided MPC** (`OmniPlanner` + `OmniActorCritic` proposals & terminal critic)
//! 3. **Omni Object-Aware MPC** (`OmniPlanner` with PoE2 `Avoid`/`Approach`/`KeepVisible` goals)
//! 4. **Scripted Tactical Oracle** (`Poe2BossArenaEnv::oracle_action`)
//! 5. **Random Policy**
//!
//! Also stress-tests `TemporalDetectEngine` live streaming detection + 1-frame blackout recovery
//! on simulated boss combat frames.

use std::fs;
use std::time::Instant;

use folo_core::Device;
use folo_core::rng::Rng as CoreRng;
use folo_data::world::{Action, ActionSpace, Environment};
use folo_data::{Image, Rng, mix_seed};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, TemporalDetectEngine,
    load_omni_actor_critic,
};
use folo_vision::boxes::Xyxy;
use folo_vision::metrics::{Evaluator, Truth};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, PlannerConfig, PlannerKind, SampleConfig};
use serde::Serialize;

use crate::sim::Poe2BossArenaEnv;
use crate::{
    CLASS_NAMES, CONTEXT_LEN, NUM_CLASSES, finite_f64, has_flag, init_device, load_omni_model_on_device,
    parse_arg, parse_arg_str, poe2_objectives, precision_label, rl_mode_label, serialize_finite_json_pretty,
    validate_known_flags, validate_subdir_name, work_dir_from_args,
};

const SIM_EVAL_VALUE_FLAGS: &[&str] = &[
    "--work-dir",
    "--device",
    "--out-subdir",
    "--episodes",
    "--max-steps",
    "--horizon",
    "--beam-width",
    "--sample-steps",
    "--seed",
];

const SIM_EVAL_BOOL_FLAGS: &[&str] = &["--tensor-cores", "--f16", "--no-fast-mpc"];

pub(crate) fn validate_sim_eval_flags(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    validate_known_flags(args, SIM_EVAL_VALUE_FLAGS, SIM_EVAL_BOOL_FLAGS)
}

pub(crate) fn build_sim_planner_configs(
    planner_cfg: &PlannerConfig,
    objectives: &[folo_api::OmniPlanObjective],
    nms: &NmsConfig,
    fast_mpc: bool,
) -> (OmniPlannerConfig, OmniPlannerConfig) {
    let pg_cfg = OmniPlannerConfig::new(planner_cfg.clone(), objectives.to_vec())
        .with_nms(nms.clone())
        .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA)
        .with_policy_prior_fraction(0.25)
        .with_policy_prior_weight(0.15)
        .with_fast_future_prior(fast_mpc)
        .with_fast_future_rl_features(fast_mpc);
    let oa_cfg = OmniPlannerConfig::new(planner_cfg.clone(), objectives.to_vec())
        .with_nms(nms.clone())
        .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA)
        .with_fast_future_prior(fast_mpc)
        .with_fast_future_rl_features(fast_mpc);
    (pg_cfg, oa_cfg)
}

fn sync_dev(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        let _ = ctx.sync();
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SimPolicyMetrics {
    pub policy_name: String,
    pub episodes: usize,
    pub mean_return: f64,
    pub mean_survival_steps: f64,
    pub boss_kill_rate_pct: f64,
    pub hero_death_rate_pct: f64,
    pub mean_damage_dealt: f64,
    pub mean_damage_taken: f64,
    pub mean_clutch_dodges: f64,
    pub mean_flasks_used: f64,
    pub mean_bursts_used: f64,
    pub plan_ms_mean: f64,
    pub plan_hz: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimTemporalCheck {
    pub clean_map50: f64,
    pub blackout_stateless_map50: f64,
    pub blackout_temporal_map50: f64,
    pub clean_per_class: [f64; NUM_CLASSES],
}

#[derive(Clone, Debug, Serialize)]
pub struct SimEvalReport {
    pub resolution: [u32; 2],
    pub episodes: usize,
    pub max_steps: u32,
    pub model_arch: String,
    pub model_params: u64,
    pub precision: String,
    pub rl_mode: String,
    pub fast_mpc: bool,
    pub temporal_check: SimTemporalCheck,
    pub policies: Vec<SimPolicyMetrics>,
}

fn validate_sim_eval_args(
    episodes: usize,
    max_steps: u32,
    horizon: usize,
    beam_width: usize,
    sample_steps: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if episodes == 0 {
        return Err("--episodes must be >= 1".into());
    }
    if max_steps == 0 {
        return Err("--max-steps must be >= 1".into());
    }
    if horizon == 0 {
        return Err("--horizon must be >= 1".into());
    }
    if beam_width == 0 {
        return Err("--beam-width must be >= 1".into());
    }
    if sample_steps == 0 {
        return Err("--sample-steps must be >= 1".into());
    }
    Ok(())
}

fn square_sim_size(image_size: [usize; 2]) -> Result<u32, Box<dyn std::error::Error>> {
    let [res_w, res_h] = image_size;
    if res_w != res_h {
        return Err(format!("sim-eval requires square model image_size, got {res_w}x{res_h}").into());
    }
    u32::try_from(res_w).map_err(|_| format!("invalid model image_size {res_w}x{res_h}").into())
}

#[allow(clippy::too_many_arguments)]
fn run_sim_policy<F>(
    policy_name: &str,
    size: u32,
    episodes: usize,
    max_steps: u32,
    seed: u64,
    dev: Device,
    mut choose_action: F,
) -> Result<SimPolicyMetrics, Box<dyn std::error::Error>>
where
    F: FnMut(
        &Poe2BossArenaEnv,
        &[Image],
        &[Action],
        &ActionSpace,
        usize,
    ) -> Result<(Action, f64), Box<dyn std::error::Error>>,
{
    let warmup = CONTEXT_LEN.saturating_sub(1);
    let mut tot_ret = 0.0f64;
    let mut tot_steps = 0.0f64;
    let mut kills = 0usize;
    let mut deaths = 0usize;
    let mut dmg_dealt = 0.0f64;
    let mut dmg_taken = 0.0f64;
    let mut clutch_dodges = 0.0f64;
    let mut flasks = 0.0f64;
    let mut bursts = 0.0f64;
    let mut plan_ms = 0.0f64;
    let mut plan_calls = 0u64;

    for ep_idx in 0..episodes {
        let mut env =
            Poe2BossArenaEnv::new(Poe2BossArenaEnv::default_config(size, max_steps + warmup as u32 + 4));
        let space = env.action_space();
        let ep_seed = mix_seed(&[seed, 0x504F_4532, ep_idx as u64]);
        let init = env.reset(ep_seed);
        let mut frames = Vec::with_capacity(max_steps as usize + 8);
        let mut actions = Vec::with_capacity(max_steps as usize + 8);
        frames.push(init.frame);
        let mut cur_done = init.done;

        for _ in 0..warmup {
            if cur_done.is_done() {
                break;
            }
            let a = env.oracle_action();
            let out = env.step(&a);
            actions.push(a);
            frames.push(out.frame);
            cur_done = out.done;
        }

        let mut ep_ret = 0.0f64;
        let mut ep_steps = 0usize;
        for _ in 0..max_steps {
            if cur_done.is_done() {
                break;
            }
            let f_start = frames.len().saturating_sub(CONTEXT_LEN);
            let a_start = actions.len().saturating_sub(CONTEXT_LEN - 1);
            let (act, ms) = choose_action(&env, &frames[f_start..], &actions[a_start..], &space, ep_idx)?;
            let out = env.step(&act);
            ep_ret += f64::from(out.reward);
            ep_steps += 1;
            plan_ms += finite_f64(ms);
            plan_calls += 1;
            actions.push(act);
            frames.push(out.frame);
            cur_done = out.done;
        }

        tot_ret += ep_ret;
        tot_steps += ep_steps as f64;
        if env.stats.boss_killed {
            kills += 1;
        }
        if env.stats.hero_died {
            deaths += 1;
        }
        dmg_dealt += f64::from(env.stats.damage_dealt);
        dmg_taken += f64::from(env.stats.damage_taken);
        clutch_dodges += f64::from(env.stats.clutch_dodges);
        flasks += f64::from(env.stats.flasks_used);
        bursts += f64::from(env.stats.bursts_used);
    }

    sync_dev(dev);
    let n = episodes.max(1) as f64;
    let ms_mean = if plan_calls > 0 { finite_f64(plan_ms / plan_calls as f64) } else { 0.0 };
    Ok(SimPolicyMetrics {
        policy_name: policy_name.to_string(),
        episodes,
        mean_return: finite_f64(tot_ret / n),
        mean_survival_steps: finite_f64(tot_steps / n),
        boss_kill_rate_pct: finite_f64(100.0 * kills as f64 / n),
        hero_death_rate_pct: finite_f64(100.0 * deaths as f64 / n),
        mean_damage_dealt: finite_f64(dmg_dealt / n),
        mean_damage_taken: finite_f64(dmg_taken / n),
        mean_clutch_dodges: finite_f64(clutch_dodges / n),
        mean_flasks_used: finite_f64(flasks / n),
        mean_bursts_used: finite_f64(bursts / n),
        plan_ms_mean: ms_mean,
        plan_hz: if ms_mean > 0.0 { finite_f64(1000.0 / ms_mean) } else { 0.0 },
    })
}

fn eval_sim_temporal(
    model: &FoloOmniModel,
    size: u32,
    sample_cfg: SampleConfig,
    seed: u64,
) -> Result<SimTemporalCheck, Box<dyn std::error::Error>> {
    let nms = NmsConfig { conf: 0.05, iou: 0.50, max_det: 32, ..NmsConfig::default() };
    let mut td = TemporalDetectEngine::with_sample_config(
        model.clone_weights()?,
        sample_cfg.with_deterministic_init(true),
        nms,
        DEFAULT_IOU_FUSION_ALPHA,
    )?;

    let mut ev_clean = Evaluator::new(NUM_CLASSES);
    let mut ev_blk_off = Evaluator::new(NUM_CLASSES);
    let mut ev_blk_on = Evaluator::new(NUM_CLASSES);
    let sf = size as f32;

    for ep in 0..8usize {
        let mut env = Poe2BossArenaEnv::new(Poe2BossArenaEnv::default_config(size, 24));
        let init = env.reset(mix_seed(&[seed, 0x7E49, ep as u64]));
        let mut frames = vec![init.frame];
        let mut boxes = vec![env.render_boxes()];
        let mut acts = Vec::new();
        for _ in 0..18 {
            let a = env.oracle_action();
            let out = env.step(&a);
            acts.push(a);
            frames.push(out.frame);
            boxes.push(env.render_boxes());
            if out.done.is_done() {
                break;
            }
        }
        if frames.len() < 12 {
            continue;
        }
        for fusion_on in [false, true] {
            td.set_use_predictive_fusion(fusion_on);
            td.reset(&frames[0], (ep * 17) as u64)?;
            for f in 1..frames.len() {
                let is_blackout = f == 6 || f == 11;
                let feed = if is_blackout {
                    Image::from_raw(frames[f].width, frames[f].height, vec![0u8; frames[f].data.len()])?
                } else {
                    frames[f].clone()
                };
                let out = td.detect_next(&feed, Some(&acts[f - 1]))?;
                let truths: Vec<Truth> = boxes[f]
                    .iter()
                    .map(|b| Truth {
                        bbox: Xyxy::new(
                            (b.cx - 0.5 * b.w) * sf,
                            (b.cy - 0.5 * b.h) * sf,
                            (b.cx + 0.5 * b.w) * sf,
                            (b.cy + 0.5 * b.h) * sf,
                        ),
                        class: b.class_id,
                    })
                    .collect();
                if is_blackout {
                    if fusion_on {
                        ev_blk_on.add_image(&out.detections, &truths);
                    } else {
                        ev_blk_off.add_image(&out.detections, &truths);
                    }
                } else if fusion_on && f >= 4 {
                    ev_clean.add_image(&out.detections, &truths);
                }
            }
        }
    }

    let rc = ev_clean.compute();
    let roff = ev_blk_off.compute();
    let ron = ev_blk_on.compute();
    let mut pc = [0.0f64; NUM_CLASSES];
    for (c, slot) in pc.iter_mut().enumerate() {
        *slot = rc.per_class.iter().find(|r| r.class == c as u32).map_or(0.0, |r| f64::from(r.map50));
    }
    Ok(SimTemporalCheck {
        clean_map50: finite_f64(f64::from(rc.map50)),
        blackout_stateless_map50: finite_f64(f64::from(roff.map50)),
        blackout_temporal_map50: finite_f64(f64::from(ron.map50)),
        clean_per_class: pc.map(finite_f64),
    })
}

pub fn run_sim_eval(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_sim_eval_flags(args)?;

    let root = work_dir_from_args(args)?;
    let out_subdir = validate_subdir_name(
        "--out-subdir",
        &parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out_sim".to_string()),
    )?;
    let out_dir = root.join(&out_subdir);
    let episodes: usize = parse_arg(args, "--episodes", 12)?;
    let max_steps: u32 = parse_arg(args, "--max-steps", 36)?;
    let horizon: usize = parse_arg(args, "--horizon", 3)?;
    let beam_width: usize = parse_arg(args, "--beam-width", 4)?;
    let sample_steps: usize = parse_arg(args, "--sample-steps", 2)?;
    let seed: u64 = parse_arg(args, "--seed", 2026)?;
    let tensor_cores = has_flag(args, "--tensor-cores");
    let want_f16 = has_flag(args, "--f16");
    let fast_mpc = !has_flag(args, "--no-fast-mpc");
    validate_sim_eval_args(episodes, max_steps, horizon, beam_width, sample_steps)?;

    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let device = init_device(&device_str, tensor_cores)?;

    let model_path = out_dir.join("omni_poe2.folo");
    let (omni_model, using_f16) = load_omni_model_on_device(&model_path, device, want_f16, true)?;
    let size = square_sim_size(omni_model.config().image_size)?;
    let model_arch = format!("folo-omni-{:?}", omni_model.config().scale).to_lowercase();
    let model_params = omni_model.num_parameters() as u64;

    // Keep OmniActorCritic in F32 even when FoloOmniModel runs in F16 on GPU.
    let ac_path = out_dir.join("omni_actor_critic_poe2.folo");
    let ac_opt: Option<OmniActorCritic> = if ac_path.exists() {
        let (ac, _) = load_omni_actor_critic(&ac_path, device)?;
        Some(ac)
    } else {
        None
    };
    let precision = precision_label(using_f16, device);
    let rl_mode = rl_mode_label(ac_opt.as_ref(), None);

    println!(
        "=== Stage 4: Closed-Loop PoE2 Boss Arena Stress-Test ({model_arch}, {:.2}M @ {size}x{size}, {precision}, {rl_mode}, fast_mpc={fast_mpc}, {episodes} eps x <= {max_steps} steps) ===",
        model_params as f64 / 1e6
    );

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, sample_steps).with_deterministic_init(true);
    let temporal_check = eval_sim_temporal(&omni_model, size, sample_cfg, seed)?;
    println!(
        "  TemporalDetect: clean mAP@50={:.3} | 1-frame blackout OFF={:.3} -> ON={:.3} ({:+.3})",
        temporal_check.clean_map50,
        temporal_check.blackout_stateless_map50,
        temporal_check.blackout_temporal_map50,
        temporal_check.blackout_temporal_map50 - temporal_check.blackout_stateless_map50
    );
    println!(
        "    per-class: {}={:.3}, {}={:.3}, {}={:.3}, {}={:.3}, {}={:.3}",
        CLASS_NAMES[0],
        temporal_check.clean_per_class[0],
        CLASS_NAMES[1],
        temporal_check.clean_per_class[1],
        CLASS_NAMES[2],
        temporal_check.clean_per_class[2],
        CLASS_NAMES[3],
        temporal_check.clean_per_class[3],
        CLASS_NAMES[4],
        temporal_check.clean_per_class[4]
    );

    let probe = Poe2BossArenaEnv::new(Poe2BossArenaEnv::default_config(size, max_steps));
    let action_space = probe.action_space();
    let objectives = poe2_objectives();
    let nms = NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() };
    let planner_cfg = PlannerConfig {
        kind: PlannerKind::BeamSearch,
        horizon,
        beam_width,
        discount: 0.95,
        terminal_penalty: 2.0,
        survival_weighting: true,
        seed,
        ..PlannerConfig::default()
    };

    let (pg_cfg, oa_cfg) = build_sim_planner_configs(&planner_cfg, &objectives, &nms, fast_mpc);
    let mut policies = Vec::new();

    if let Some(ac) = ac_opt {
        // 1. Sub-ms Imagination RL Actor (strict F32 actor/critic on F32 or F16 world model)
        let mut rl_eng = OmniRolloutEngine::new(omni_model.clone_weights()?, sample_cfg, seed ^ 0xA101)?;
        let mut rl_rng = CoreRng::seed(seed ^ 0xA102);
        let m_actor = run_sim_policy(
            "Omni Imagination RL Actor",
            size,
            episodes,
            max_steps,
            seed,
            device,
            |_, frames, acts, sp, ep_idx| {
                sync_dev(device);
                let ts = Instant::now();
                rl_eng.reset_frames_with_actions(frames, acts, Some(seed ^ ep_idx as u64))?;
                let a = folo_core::with_autocast(false, || {
                    ac.select_action(rl_eng.omni_model(), rl_eng.state(), sp, true, &mut rl_rng)
                })?;
                sync_dev(device);
                Ok((a, ts.elapsed().as_secs_f64() * 1000.0))
            },
        )?;
        policies.push(m_actor);

        // 2. Policy-Guided GPU MPC (OmniPlanner + OmniActorCritic + fast FuturePyramid reuse)
        let mut pg_planner =
            OmniPlanner::new(omni_model.clone_weights()?, sample_cfg, action_space.clone(), pg_cfg)?
                .with_actor_critic(ac)?;
        let mut last_ep = usize::MAX;
        let m_pg = run_sim_policy(
            "Omni Policy-Guided GPU MPC",
            size,
            episodes,
            max_steps,
            seed,
            device,
            |_, frames, acts, _, ep_idx| {
                if ep_idx != last_ep {
                    pg_planner.reset_warm_start();
                    last_ep = ep_idx;
                }
                sync_dev(device);
                let ts = Instant::now();
                let res = pg_planner.plan_from_context_frames_with_actions(frames, acts)?;
                sync_dev(device);
                Ok((res.best_action, ts.elapsed().as_secs_f64() * 1000.0))
            },
        )?;
        policies.push(m_pg);
    }

    // 3. Object-Aware GPU MPC (OmniPlanner without actor-critic + fast FuturePyramid reuse)
    let mut oa_planner = OmniPlanner::new(omni_model.clone_weights()?, sample_cfg, action_space, oa_cfg)?;
    let mut last_oa_ep = usize::MAX;
    let m_oa = run_sim_policy(
        "Omni Object-Aware GPU MPC",
        size,
        episodes,
        max_steps,
        seed,
        device,
        |_, frames, acts, _, ep_idx| {
            if ep_idx != last_oa_ep {
                oa_planner.reset_warm_start();
                last_oa_ep = ep_idx;
            }
            sync_dev(device);
            let ts = Instant::now();
            let res = oa_planner.plan_from_context_frames_with_actions(frames, acts)?;
            sync_dev(device);
            Ok((res.best_action, ts.elapsed().as_secs_f64() * 1000.0))
        },
    )?;
    policies.push(m_oa);

    // 4. Scripted Tactical Oracle (upper bound)
    let m_oracle = run_sim_policy(
        "Scripted PoE2 Tactical Oracle",
        size,
        episodes,
        max_steps,
        seed,
        Device::Cpu,
        |env, _, _, _, _| Ok((env.oracle_action(), 0.005)),
    )?;
    policies.push(m_oracle);

    // 5. Random Baseline
    let mut rand_rng = Rng::derive(&[seed, 0xBAD0_5EED]);
    let m_rand = run_sim_policy(
        "Random 8-Action Baseline",
        size,
        episodes,
        max_steps,
        seed,
        Device::Cpu,
        |_, _, _, sp, _| Ok((Action::Discrete(rand_rng.below(sp.size()) as u32), 0.001)),
    )?;
    policies.push(m_rand);

    println!("\n--- Closed-Loop PoE2 Boss Arena Showdown ---");
    for p in &policies {
        println!(
            "  {:30} | Ret={:+6.2} | Surv={:4.1} | Kill={:5.1}% | Death={:5.1}% | Dmg={:4.2}/{:4.2} | ClutchDodge={:.2} | Flask={:.2} | {:6.2}ms ({:.1}Hz)",
            p.policy_name,
            p.mean_return,
            p.mean_survival_steps,
            p.boss_kill_rate_pct,
            p.hero_death_rate_pct,
            p.mean_damage_dealt,
            p.mean_damage_taken,
            p.mean_clutch_dodges,
            p.mean_flasks_used,
            p.plan_ms_mean,
            p.plan_hz
        );
    }

    let report = SimEvalReport {
        resolution: [size, size],
        episodes,
        max_steps,
        model_arch,
        model_params,
        precision,
        rl_mode,
        fast_mpc,
        temporal_check,
        policies,
    };
    let out_path = out_dir.join("sim_eval_results.json");
    fs::write(&out_path, serialize_finite_json_pretty(&report)?)?;
    println!(
        "\nSaved closed-loop PoE2 sim evaluation -> {} ({:.1}s)",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_eval_validates_args_square_size_and_propagates_policy_errors() {
        assert!(validate_sim_eval_args(1, 1, 1, 1, 1).is_ok());
        assert!(validate_sim_eval_args(0, 1, 1, 1, 1).is_err());
        assert!(validate_sim_eval_args(1, 0, 1, 1, 1).is_err());

        assert_eq!(square_sim_size([96, 96]).unwrap(), 96);
        assert!(square_sim_size([192, 128]).is_err());

        let res = run_sim_policy("Failing Policy", 64, 1, 4, 42, Device::Cpu, |_, _, _, _, _| {
            Err("simulated GPU failure".into())
        });
        assert!(res.is_err());
        assert!(res.unwrap_err().to_string().contains("simulated GPU failure"));
    }

    #[test]
    fn sim_eval_flags_and_fast_mpc_config_builder() {
        let ok: Vec<String> =
            ["--work-dir", "work-omni-poe2", "--tensor-cores", "--f16", "--no-fast-mpc", "--episodes", "4"]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
        assert!(validate_sim_eval_flags(&ok).is_ok());
        assert!(validate_sim_eval_flags(&["--bad-flag".to_string()]).is_err());

        let pcfg = PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            beam_width: 4,
            ..PlannerConfig::default()
        };
        let objs = poe2_objectives();
        let nms = NmsConfig::default();

        let (pg_fast, oa_fast) = build_sim_planner_configs(&pcfg, &objs, &nms, true);
        assert!(pg_fast.fast_future_prior && pg_fast.fast_future_rl_features);
        assert!(oa_fast.fast_future_prior && oa_fast.fast_future_rl_features);

        let (pg_slow, oa_slow) = build_sim_planner_configs(&pcfg, &objs, &nms, false);
        assert!(!pg_slow.fast_future_prior && !pg_slow.fast_future_rl_features);
        assert!(!oa_slow.fast_future_prior && !oa_slow.fast_future_rl_features);
    }
}
