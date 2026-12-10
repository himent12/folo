//! `folo omni plan`: Object-Aware MPC planning via `OmniPlanner` (`exhaustive`, `beam`, `cem`,
//! `mppi`) over repeatable `--objective` specs, from a built-in environment or an RGB image.

use std::time::Instant;

use folo_api::{OmniAxis, OmniPlanObjective, json};
use folo_data::Image;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, create_env};
use folo_omni::{OmniPlanner, OmniPlannerConfig, OmniRolloutEngine};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig};
use serde_json::{Value, json};

use crate::bench::usage_err;
use crate::cli::{OmniPlanArgs, OmniStrategyArg, bounds};
use crate::output::{CliError, Out};
use crate::world::rollout::fit_frame;
use crate::world::{
    describe_action_space, device_label, invalid_config, resolve_world_device, solver_name, validate_env_name,
};

use super::{
    SharedOmniModel, check_omni_action_space_compat, describe_action, load_omni_model, load_omni_policy,
    load_rgb_image, model_size_u32, omni_error, resolve_omni_action_space,
};

#[derive(Debug, Clone)]
pub(super) struct ParsedObjectives {
    pub(super) planner_objectives: Vec<OmniPlanObjective>,
    pub(super) extra_terminal_penalty: f64,
    pub(super) has_survive: bool,
    pub(super) wire_specs: Vec<Value>,
}

pub(super) fn plan(args: OmniPlanArgs, out: Out) -> Result<(), CliError> {
    validate_plan_args(&args)?;

    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;
    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni plan", &args.device)?;
    let (model, meta) = load_omni_model(&args.model, device)?;
    let target_size = model_size_u32(&meta);
    let ctx_len = meta.model.context_len;
    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps);

    let loaded_policy = match &args.policy {
        Some(policy_path) => Some((policy_path.as_path(), load_omni_policy(policy_path, device)?)),
        None => None,
    };

    let (action_space, source_kind) = if let Some(ref env_id) = env_name {
        let probe_cfg = EnvConfig {
            resolution: [target_size[0].max(32), target_size[1].max(32)],
            fps: 15.0,
            max_steps: 32,
            continuous: Some(meta.model.action.is_continuous()),
        };
        let probe_env = create_env(env_id, probe_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let space = probe_env.action_space();
        drop(probe_env);
        check_omni_action_space_compat(&meta, &space, &format!("environment `{env_id}`"))?;
        if let Some((policy_path, (_, ref ac_meta))) = loaded_policy
            && ac_meta.action_space != space
        {
            return Err(invalid_config(format!(
                "policy {} action space ({}) does not match environment `{env_id}` action space ({})",
                json::path(policy_path),
                describe_action_space(&ac_meta.action_space),
                describe_action_space(&space),
            )));
        }
        (space, "env")
    } else if let Some((policy_path, (_, ref ac_meta))) = loaded_policy {
        if let Some(ref model_space) = meta.action_space {
            if ac_meta.action_space != *model_space {
                return Err(invalid_config(format!(
                    "policy {} action space ({}) does not match model action space ({})",
                    json::path(policy_path),
                    describe_action_space(&ac_meta.action_space),
                    describe_action_space(model_space),
                )));
            }
            (model_space.clone(), "image")
        } else {
            let policy_act_cfg = WorldActionConfig::from_action_space(&ac_meta.action_space)
                .map_err(|e| omni_error("omni plan", e.into()))?;
            if policy_act_cfg != model.config().action {
                return Err(invalid_config(format!(
                    "policy {} action space ({}) does not match model action config {:?}",
                    json::path(policy_path),
                    describe_action_space(&ac_meta.action_space),
                    model.config().action,
                )));
            }
            (ac_meta.action_space.clone(), "image")
        }
    } else {
        (resolve_omni_action_space(&meta), "image")
    };

    let parsed_objs = parse_objectives(&args.objectives)?;
    let (strategy_arg, planner_cfg) =
        build_planner_config(&args, &action_space, parsed_objs.extra_terminal_penalty)?;
    let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };
    let omni_planner_cfg =
        OmniPlannerConfig::new(planner_cfg.clone(), parsed_objs.planner_objectives.clone())
            .with_nms(nms)
            .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA)
            .with_policy_prior_fraction(args.policy_prior_fraction)
            .with_policy_prior_weight(args.policy_prior_weight)
            .with_fast_future_prior(args.fast_future_prior)
            .with_fast_future_rl_features(args.fast_future_rl);

    let shared = SharedOmniModel::new(model);
    let mut planner = OmniPlanner::new(shared.clone(), sample, action_space.clone(), omni_planner_cfg)
        .map_err(|e| omni_error("omni plan", e))?;
    let policy_guided = if let Some((_, (ac, _))) = loaded_policy {
        planner = planner.with_actor_critic(ac).map_err(|e| omni_error("omni plan", e))?;
        true
    } else {
        false
    };

    let t_all = Instant::now();
    let mut total_planning_ms = 0.0f64;
    let mut total_return = 0.0f64;
    let mut total_expected_return = 0.0f64;
    let mut total_survival_prob = 0.0f64;
    let mut total_branches = 0usize;
    let mut total_imagined_steps = 0usize;
    let mut decisions = Vec::with_capacity(args.steps);

    if let Some(ref env_id) = env_name {
        let env_cfg = EnvConfig {
            resolution: [target_size[0].max(32), target_size[1].max(32)],
            fps: 15.0,
            max_steps: u32::try_from(args.steps.saturating_add(16)).unwrap_or(u32::MAX),
            continuous: Some(action_space.is_continuous()),
        };
        let mut env = create_env(env_id, env_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let init = env.reset(args.seed);
        let mut ctx_frames: Vec<Image> = vec![fit_frame(init.frame, target_size)];
        let mut ctx_actions: Vec<Action> = Vec::new();

        for step_idx in 0..args.steps {
            let t0 = Instant::now();
            let res = planner
                .plan_from_context_frames_with_actions(&ctx_frames, &ctx_actions)
                .map_err(|e| omni_error("omni plan", e))?;
            let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let st = env.step(&res.best_action);
            let env_reward = f64::from(st.reward);
            total_return += env_reward;
            total_planning_ms += plan_ms;
            total_expected_return += f64::from(res.expected_return);
            total_survival_prob += f64::from(res.survival_prob);
            total_branches = total_branches.saturating_add(res.branches_evaluated);
            total_imagined_steps = total_imagined_steps.saturating_add(res.imagined_steps);

            let action_desc = describe_action(&res.best_action, Some(&action_space));
            let mut dec = json!({
                "event": "decision",
                "step": step_idx,
                "best_action": res.best_action,
                "action_desc": action_desc,
                "expected_return": res.expected_return,
                "survival_prob": res.survival_prob,
                "env_reward": env_reward,
                "branches_evaluated": res.branches_evaluated,
                "imagined_steps": res.imagined_steps,
                "plan_ms": plan_ms,
            });
            folo_api::json::clean_floats(&mut dec);
            out.record(&dec);
            out.human(format!(
                "  step {:>3}  action={action_desc}  expected={:+.3}  env_rew={env_reward:+.3}  branches={}  {plan_ms:.2} ms",
                step_idx, res.expected_return, res.branches_evaluated
            ));
            decisions.push(dec);

            ctx_frames.push(fit_frame(st.frame, target_size));
            ctx_actions.push(res.best_action);
            while ctx_frames.len() > ctx_len {
                ctx_frames.remove(0);
            }
            while ctx_actions.len() > ctx_frames.len().saturating_sub(1) {
                ctx_actions.remove(0);
            }
            if st.done.is_done() {
                break;
            }
        }
    } else {
        let img_path = args.image.as_deref().expect("clap group requires --env or --image");
        let seed_frame = fit_frame(load_rgb_image(img_path)?, target_size);
        let mut rollout_engine =
            OmniRolloutEngine::new(shared, sample, args.seed).map_err(|e| omni_error("omni plan", e))?;
        rollout_engine
            .reset_frames(&[seed_frame], Some(mix_seed(&[args.seed, 0x0A11_504C])))
            .map_err(|e| omni_error("omni plan", e))?;

        for step_idx in 0..args.steps {
            let t0 = Instant::now();
            let res =
                planner.plan_from_state(rollout_engine.state()).map_err(|e| omni_error("omni plan", e))?;
            let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_planning_ms += plan_ms;
            total_expected_return += f64::from(res.expected_return);
            total_survival_prob += f64::from(res.survival_prob);
            total_branches = total_branches.saturating_add(res.branches_evaluated);
            total_imagined_steps = total_imagined_steps.saturating_add(res.imagined_steps);

            let st = rollout_engine.step(&res.best_action).map_err(|e| omni_error("omni plan", e))?;
            let imagined_reward = st.reward().map_err(|e| omni_error("omni plan", e))?;
            total_return += f64::from(imagined_reward.unwrap_or(0.0));
            let terminated = matches!(
                st.done().map_err(|e| omni_error("omni plan", e))?,
                Some(DoneFlag::Terminated | DoneFlag::Truncated)
            );

            let action_desc = describe_action(&res.best_action, Some(&action_space));
            let mut dec = json!({
                "event": "decision",
                "step": step_idx,
                "best_action": res.best_action,
                "action_desc": action_desc,
                "expected_return": res.expected_return,
                "survival_prob": res.survival_prob,
                "imagined_reward": imagined_reward,
                "branches_evaluated": res.branches_evaluated,
                "imagined_steps": res.imagined_steps,
                "plan_ms": plan_ms,
            });
            folo_api::json::clean_floats(&mut dec);
            out.record(&dec);
            out.human(format!(
                "  step {:>3}  action={action_desc}  expected={:+.3}  branches={}  {plan_ms:.2} ms",
                step_idx, res.expected_return, res.branches_evaluated
            ));
            decisions.push(dec);
            if terminated {
                break;
            }
        }
    }

    let n = decisions.len().max(1) as f64;
    let mean_plan_ms = total_planning_ms / n;
    let plan_hz = if mean_plan_ms > 0.0 { 1000.0 / mean_plan_ms } else { 0.0 };
    let secs = t_all.elapsed().as_secs_f64();
    let best_action = decisions.first().and_then(|d| d.get("best_action")).cloned();
    let best_action_desc = decisions.first().and_then(|d| d.get("action_desc")).cloned();

    let mut rec = json!({
        "event": "done",
        "model": json::path(&args.model),
        "scale": meta.model.scale.as_str(),
        "source": source_kind,
        "env": env_name,
        "image": args.image.as_deref().map(json::path),
        "device": device_label(device),
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "strategy": strategy_arg.as_str(),
        "horizon": planner_cfg.horizon,
        "policy_guided": policy_guided,
        "policy": args.policy.as_deref().map(json::path),
        "policy_prior_fraction": args.policy_prior_fraction,
        "policy_prior_weight": args.policy_prior_weight,
        "fast_future_prior": args.fast_future_prior,
        "fast_future_rl": args.fast_future_rl,
        "tensor_cores": args.tensor_cores,
        "objectives": parsed_objs.wire_specs,
        "steps_executed": decisions.len(),
        "best_action": best_action,
        "best_action_desc": best_action_desc,
        "total_return": total_return,
        "mean_expected_return": total_expected_return / n,
        "mean_survival_prob": total_survival_prob / n,
        "mean_branches_evaluated": total_branches as f64 / n,
        "mean_imagined_steps": total_imagined_steps as f64 / n,
        "mean_planning_ms": mean_plan_ms,
        "plan_hz": plan_hz,
        "seconds": secs,
    });
    folo_api::json::clean_floats(&mut rec);
    out.record(&rec);
    out.human(format!(
        "omni plan ({}, {source_kind}, horizon={}, policy={})  {} decision(s)  mean_plan={mean_plan_ms:.2} ms ({plan_hz:.1} Hz) in {secs:.2}s",
        strategy_arg.as_str(),
        planner_cfg.horizon,
        if policy_guided { "on" } else { "off" },
        decisions.len(),
    ));
    Ok(())
}

fn validate_plan_args(args: &OmniPlanArgs) -> Result<(), CliError> {
    if let Some(ref policy) = args.policy
        && policy.as_os_str().is_empty()
    {
        return Err(usage_err("--policy path must not be empty"));
    }
    let check_pos = |name: &str, v: usize| -> Result<(), CliError> {
        if !bounds::POSITIVE_INT.contains_u64(v as u64) {
            return Err(invalid_config(format!("{name} must be at least 1, got {v}")));
        }
        Ok(())
    };
    check_pos("--horizon", args.horizon)?;
    if let Some(s) = args.samples {
        check_pos("--samples", s)?;
    }
    if let Some(k) = args.beam_width {
        check_pos("--beam-width", k)?;
    }
    if let Some(i) = args.iterations {
        check_pos("--iterations", i)?;
    }
    if let Some(e) = args.elites {
        check_pos("--elites", e)?;
    }
    check_pos("--steps", args.steps)?;
    if let Some(d) = args.denoise_steps {
        check_pos("--denoise-steps", d)?;
    }
    if !bounds::WORLD_DISCOUNT.contains_f64(args.discount)
        || (args.discount as f32) <= 0.0
        || (args.discount as f32) > 1.0
    {
        return Err(invalid_config(format!(
            "--discount must be finite and in (0, 1], got {}",
            args.discount
        )));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(args.terminal_penalty)
        || !(args.terminal_penalty as f32).is_finite()
    {
        return Err(invalid_config(format!(
            "--terminal-penalty must be finite and >= 0, got {}",
            args.terminal_penalty
        )));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.policy_prior_fraction)) {
        return Err(invalid_config(format!(
            "--policy-prior-fraction must be finite in 0..=1, got {}",
            args.policy_prior_fraction
        )));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.policy_prior_weight)) {
        return Err(invalid_config(format!(
            "--policy-prior-weight must be finite and >= 0, got {}",
            args.policy_prior_weight
        )));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.conf)) {
        return Err(invalid_config(format!("--conf must be finite in 0..=1, got {}", args.conf)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.iou)) {
        return Err(invalid_config(format!("--iou must be finite in 0..=1, got {}", args.iou)));
    }
    Ok(())
}

fn build_planner_config(
    args: &OmniPlanArgs,
    action_space: &ActionSpace,
    extra_terminal_penalty: f64,
) -> Result<(OmniStrategyArg, PlannerConfig), CliError> {
    let strategy_arg = args.strategy.unwrap_or(match action_space {
        ActionSpace::Discrete { .. } => OmniStrategyArg::Beam,
        ActionSpace::Continuous { .. } => OmniStrategyArg::Cem,
    });
    let kind = strategy_arg.to_planner_kind();
    let defaults = PlannerConfig::default();

    let max_branches = match (kind, args.samples) {
        (PlannerKind::Exhaustive, Some(n)) => n,
        _ => defaults.max_branches,
    };
    let num_samples = match (kind, args.samples) {
        (PlannerKind::Cem | PlannerKind::Mppi, Some(n)) => n,
        _ => defaults.num_samples,
    };
    let num_elites = match args.elites {
        Some(e) => e,
        None => (num_samples / 4).clamp(1, 8).min(num_samples),
    };
    let iterations = match args.iterations {
        Some(i) => i,
        None => match kind {
            PlannerKind::Mppi => 1,
            PlannerKind::Cem => defaults.iterations,
            PlannerKind::Exhaustive | PlannerKind::BeamSearch => 1,
        },
    };
    let continuous_branch_factor = match (kind, args.samples) {
        (PlannerKind::BeamSearch, Some(n)) if matches!(action_space, ActionSpace::Continuous { .. }) => n,
        _ => defaults.continuous_branch_factor,
    };
    let beam_width = match args.beam_width {
        Some(k) => k,
        None => match (kind, args.samples, action_space) {
            (PlannerKind::BeamSearch, Some(n), ActionSpace::Discrete { names }) => {
                (n / names.len().max(1)).max(1)
            }
            _ => 4,
        },
    };
    let terminal_penalty = args.terminal_penalty + extra_terminal_penalty;
    if !(terminal_penalty as f32).is_finite() || terminal_penalty < 0.0 {
        return Err(invalid_config(format!("effective terminal penalty `{terminal_penalty}` is invalid")));
    }

    let cfg = PlannerConfig {
        kind,
        horizon: args.horizon,
        discount: args.discount as f32,
        terminal_penalty: terminal_penalty as f32,
        survival_weighting: true,
        seed: args.seed,
        max_branches,
        beam_width,
        continuous_branch_factor,
        num_samples,
        num_elites,
        iterations,
        ..defaults
    };
    cfg.validate(action_space).map_err(|e| omni_error("omni plan", e.into()))?;
    Ok((strategy_arg, cfg))
}

/// Parse repeatable `--objective` CLI specs into [`OmniPlanObjective`]s plus optional `survive`
/// terminal penalty and structured JSON descriptors.
pub(super) fn parse_objectives(specs: &[String]) -> Result<ParsedObjectives, CliError> {
    if specs.is_empty() {
        let def = OmniPlanObjective::NeuralReward { weight: 1.0 };
        return Ok(ParsedObjectives {
            wire_specs: vec![serde_json::to_value(&def).expect("objective serializes")],
            planner_objectives: vec![def],
            extra_terminal_penalty: 0.0,
            has_survive: false,
        });
    }

    let mut planner_objectives = Vec::new();
    let mut wire_specs = Vec::new();
    let mut extra_terminal_penalty = 0.0f64;
    let mut has_survive = false;

    for raw in specs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(invalid_config("--objective spec must not be empty"));
        }
        let parts: Vec<&str> = trimmed.split(':').map(str::trim).collect();
        let kind = parts[0].to_ascii_lowercase().replace('_', "-");

        match kind.as_str() {
            "neural-reward" => {
                let weight = match parts.as_slice() {
                    [_] => 1.0f32,
                    [_, w] => parse_finite_f32(w, raw, "weight")?,
                    _ => return Err(bad_objective(raw, "expected `neural-reward[:weight]`")),
                };
                let obj = OmniPlanObjective::NeuralReward { weight };
                wire_specs.push(serde_json::to_value(&obj).expect("serializes"));
                planner_objectives.push(obj);
            }
            "approach" => {
                let (actor, target, weight) = match parts.as_slice() {
                    [_, a, t] => (*a, *t, 1.0f32),
                    [_, a, t, w] => (*a, *t, parse_finite_f32(w, raw, "weight")?),
                    _ => return Err(bad_objective(raw, "expected `approach:<actor>:<target>[:weight]`")),
                };
                let obj = OmniPlanObjective::Approach {
                    actor_class: actor.to_string(),
                    target_class: target.to_string(),
                    weight,
                };
                wire_specs.push(serde_json::to_value(&obj).expect("serializes"));
                planner_objectives.push(obj);
            }
            "avoid" => {
                const DEFAULT_MIN_DIST: f32 = 0.25;
                let (actor, hazard, min_dist_norm, penalty) = match parts.as_slice() {
                    [_, a, h] => (*a, *h, DEFAULT_MIN_DIST, 1.0f32),
                    [_, a, h, w] => (*a, *h, DEFAULT_MIN_DIST, parse_finite_f32(w, raw, "weight")?),
                    [_, a, h, d, p] => {
                        let dist = parse_finite_f32(d, raw, "min_dist_norm")?;
                        if dist <= 0.0 || dist > 1.5 {
                            return Err(bad_objective(raw, "avoid min_dist_norm must be in (0, 1.5]"));
                        }
                        (*a, *h, dist, parse_finite_f32(p, raw, "penalty")?)
                    }
                    _ => {
                        return Err(bad_objective(
                            raw,
                            "expected `avoid:<actor>:<hazard>[:weight]` or `avoid:<actor>:<hazard>:<min_dist>:<penalty>`",
                        ));
                    }
                };
                let obj = OmniPlanObjective::Avoid {
                    actor_class: actor.to_string(),
                    hazard_class: hazard.to_string(),
                    min_dist_norm,
                    penalty,
                };
                wire_specs.push(serde_json::to_value(&obj).expect("serializes"));
                planner_objectives.push(obj);
            }
            "align-axis" | "align-x" | "align-y" => {
                let (actor, target, axis, weight) = if kind == "align-axis" {
                    match parts.as_slice() {
                        [_, a, t, ax] => (*a, *t, parse_axis(ax, raw)?, 1.0f32),
                        [_, a, t, ax, w] => {
                            (*a, *t, parse_axis(ax, raw)?, parse_finite_f32(w, raw, "weight")?)
                        }
                        _ => {
                            return Err(bad_objective(
                                raw,
                                "expected `align-axis:<actor>:<target>:<x|y>[:weight]`",
                            ));
                        }
                    }
                } else {
                    let axis = if kind == "align-x" { OmniAxis::X } else { OmniAxis::Y };
                    match parts.as_slice() {
                        [_, a, t] => (*a, *t, axis, 1.0f32),
                        [_, a, t, w] => (*a, *t, axis, parse_finite_f32(w, raw, "weight")?),
                        _ => return Err(bad_objective(raw, "expected `align-x:<actor>:<target>[:weight]`")),
                    }
                };
                let obj = OmniPlanObjective::AlignAxis {
                    actor_class: actor.to_string(),
                    target_class: target.to_string(),
                    axis,
                    weight,
                };
                wire_specs.push(serde_json::to_value(&obj).expect("serializes"));
                planner_objectives.push(obj);
            }
            "keep-visible" => {
                let (class_name, bonus) = match parts.as_slice() {
                    [_, c] => (*c, 1.0f32),
                    [_, c, b] => (*c, parse_finite_f32(b, raw, "bonus")?),
                    _ => return Err(bad_objective(raw, "expected `keep-visible:<class>[:bonus]`")),
                };
                let obj = OmniPlanObjective::KeepVisible { class_name: class_name.to_string(), bonus };
                wire_specs.push(serde_json::to_value(&obj).expect("serializes"));
                planner_objectives.push(obj);
            }
            "survive" => {
                let weight = match parts.as_slice() {
                    [_] => 1.0f32,
                    [_, w] => parse_finite_f32(w, raw, "weight")?,
                    _ => return Err(bad_objective(raw, "expected `survive[:weight]`")),
                };
                if weight < 0.0 {
                    return Err(bad_objective(raw, "survive weight must be >= 0"));
                }
                has_survive = true;
                extra_terminal_penalty += f64::from(weight);
                wire_specs.push(json!({ "kind": "survive", "weight": weight }));
            }
            _ => {
                return Err(bad_objective(
                    raw,
                    "supported objectives: `neural-reward`, `approach:<actor>:<target>[:weight]`, `avoid:<actor>:<target>[:weight]`, `align-axis:<actor>:<target>:<x|y>[:weight]`, `keep-visible:<class>[:bonus]`, `survive[:weight]`",
                ));
            }
        }
    }

    Ok(ParsedObjectives { planner_objectives, extra_terminal_penalty, has_survive, wire_specs })
}

fn parse_finite_f32(s: &str, raw: &str, label: &str) -> Result<f32, CliError> {
    s.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| bad_objective(raw, &format!("invalid {label} `{s}` (expected finite number)")))
}

fn parse_axis(s: &str, raw: &str) -> Result<OmniAxis, CliError> {
    OmniAxis::parse(&s.to_ascii_lowercase())
        .ok_or_else(|| bad_objective(raw, &format!("invalid axis `{s}` (expected `x` or `y`)")))
}

fn bad_objective(raw: &str, detail: &str) -> CliError {
    invalid_config(format!("invalid --objective `{raw}`: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_objectives_supports_all_cli_specs_and_rejects_bad_inputs() {
        let parsed = parse_objectives(&[
            "neural-reward:1.5".into(),
            "approach:player:star:2.0".into(),
            "avoid:player:obstacle:3.0".into(),
            "align-axis:paddle:ball:y:1.25".into(),
            "keep-visible:ball:0.5".into(),
            "survive:4.0".into(),
        ])
        .expect("valid specs parse");
        assert_eq!(parsed.planner_objectives.len(), 5);
        assert_eq!(parsed.wire_specs.len(), 6);
        assert!((parsed.extra_terminal_penalty - 4.0).abs() < 1e-6);

        for bad in [
            "",
            "bogus:a:b",
            "approach:player",
            "avoid:player:obs:0.0:1.0",
            "reach-zone:player:0.2,0.2,0.8,0.8:1.5",
            "survive:-1.0",
            "neural-reward:nan",
        ] {
            let err = parse_objectives(&[bad.into()]).expect_err(&format!("expected failure for `{bad}`"));
            assert_eq!(err.code, "invalid_config", "{bad}: {err:?}");
        }
    }
}
