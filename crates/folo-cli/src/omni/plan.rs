//! `folo omni plan`: Object-Aware MPC planning via `OmniPlanner` (`exhaustive`, `beam`, `cem`,
//! `mppi`) over repeatable `--objective` specs, from a built-in environment or an RGB image.

use std::time::Instant;

use folo_api::{OmniAxis, OmniPlanObjective, json};
use folo_core::Device;
use folo_data::Image;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, Environment, create_env};
use folo_omni::{OmniModel, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, OmniWeightsMeta};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{PlannerConfig, SampleConfig, WorldActionConfig};
use serde_json::{Value, json};

use crate::cli::{OmniPlanArgs, OmniStrategyArg, bounds};
use crate::output::{CliError, Out};
use crate::world::plan::{SharedWorldModel, build_planner_config_common};
use crate::world::rollout::fit_frame;
use crate::world::{
    check_non_empty_path, check_non_neg_f32, check_pos, check_unit_f32, describe_action_space, device_label,
    invalid_config, probe_env_action_space, resolve_world_device, solver_name, validate_env_name,
};

use super::{
    LoadedOmniModel, check_omni_action_space_compat, describe_action, load_omni_model, load_omni_policy,
    load_rgb_image, model_size_u32, omni_error, resolve_omni_action_space,
};

#[derive(Debug, Clone)]
pub(super) struct ParsedObjectives {
    pub(super) planner_objectives: Vec<OmniPlanObjective>,
    pub(super) extra_terminal_penalty: f64,
    pub(super) has_survive: bool,
    pub(super) wire_specs: Vec<Value>,
}

enum OmniPlanEnv<M: OmniModel + 'static> {
    Env {
        env: Box<dyn Environment>,
        ctx_frames: Vec<Image>,
        ctx_actions: Vec<Action>,
        ctx_len: usize,
        target_size: [u32; 2],
    },
    Image {
        engine: Box<OmniRolloutEngine<SharedWorldModel<M>>>,
    },
}

pub(super) fn plan(args: OmniPlanArgs, out: Out) -> Result<(), CliError> {
    validate_plan_args(&args)?;

    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;
    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni plan", &args.device)?;
    let (loaded, meta) = load_omni_model(&args.model, args.vae.as_deref(), device, "omni plan")?;
    match loaded {
        LoadedOmniModel::Pixel(model) => plan_with_model(model, meta, args, env_name, device, out),
        LoadedOmniModel::Latent(model) => plan_with_model(model, meta, args, env_name, device, out),
    }
}

fn plan_with_model<M: OmniModel + 'static>(
    model: M,
    meta: OmniWeightsMeta,
    args: OmniPlanArgs,
    env_name: Option<String>,
    device: Device,
    out: Out,
) -> Result<(), CliError> {
    let (target_size, ctx_len) = (model_size_u32(&meta), meta.model.context_len);
    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps);

    let loaded_policy = match &args.policy {
        Some(p) => Some((p.as_path(), load_omni_policy(p, device)?)),
        None => None,
    };

    let (action_space, source_kind) = if let Some(ref env_id) = env_name {
        let space = probe_env_action_space(
            env_id,
            [target_size[0].max(32), target_size[1].max(32)],
            meta.model.action.is_continuous(),
        )?;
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

    let shared = SharedWorldModel::new(model);
    let mut planner = OmniPlanner::new(shared.clone(), sample, action_space.clone(), omni_planner_cfg)
        .map_err(|e| omni_error("omni plan", e))?;
    let policy_guided = if let Some((_, (ac, _))) = loaded_policy {
        planner = planner.with_actor_critic(ac).map_err(|e| omni_error("omni plan", e))?;
        true
    } else {
        false
    };

    let t_all = Instant::now();
    let mut plan_env = if let Some(ref env_id) = env_name {
        let env_cfg = EnvConfig {
            resolution: [target_size[0].max(32), target_size[1].max(32)],
            fps: 15.0,
            max_steps: u32::try_from(args.steps.saturating_add(16)).unwrap_or(u32::MAX),
            continuous: Some(action_space.is_continuous()),
        };
        let mut env = create_env(env_id, env_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let init = env.reset(args.seed);
        OmniPlanEnv::Env {
            env,
            ctx_frames: vec![fit_frame(init.frame, target_size)],
            ctx_actions: Vec::new(),
            ctx_len,
            target_size,
        }
    } else {
        let seed_frame = fit_frame(load_rgb_image(args.image.as_deref().expect("clap group"))?, target_size);
        let mut engine =
            OmniRolloutEngine::new(shared, sample, args.seed).map_err(|e| omni_error("omni plan", e))?;
        engine
            .reset_frames(&[seed_frame], Some(mix_seed(&[args.seed, 0x0A11_504C])))
            .map_err(|e| omni_error("omni plan", e))?;
        OmniPlanEnv::Image { engine: Box::new(engine) }
    };

    let (mut total_planning_ms, mut total_return, mut total_expected_return, mut total_survival_prob) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut total_branches, mut total_imagined_steps) = (0usize, 0usize);
    let mut decisions = Vec::with_capacity(args.steps);

    for step_idx in 0..args.steps {
        let t0 = Instant::now();
        let res = match &plan_env {
            OmniPlanEnv::Env { ctx_frames, ctx_actions, .. } => {
                planner.plan_from_context_frames_with_actions(ctx_frames, ctx_actions)
            }
            OmniPlanEnv::Image { engine } => planner.plan_from_state(engine.state()),
        }
        .map_err(|e| omni_error("omni plan", e))?;
        let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_planning_ms += plan_ms;
        total_expected_return += f64::from(res.expected_return);
        total_survival_prob += f64::from(res.survival_prob);
        total_branches = total_branches.saturating_add(res.branches_evaluated);
        total_imagined_steps = total_imagined_steps.saturating_add(res.imagined_steps);

        let action_desc = describe_action(&res.best_action, Some(&action_space));
        let (reward_field, reward_val, terminated, human_rew) = match &mut plan_env {
            OmniPlanEnv::Env { env, ctx_frames, ctx_actions, ctx_len, target_size } => {
                let st = env.step(&res.best_action);
                let env_reward = f64::from(st.reward);
                total_return += env_reward;
                ctx_frames.push(fit_frame(st.frame, *target_size));
                ctx_actions.push(res.best_action.clone());
                while ctx_frames.len() > *ctx_len {
                    ctx_frames.remove(0);
                }
                while ctx_actions.len() > ctx_frames.len().saturating_sub(1) {
                    ctx_actions.remove(0);
                }
                ("env_reward", json!(env_reward), st.done.is_done(), format!("  env_rew={env_reward:+.3}"))
            }
            OmniPlanEnv::Image { engine } => {
                let st = engine.step(&res.best_action).map_err(|e| omni_error("omni plan", e))?;
                let imagined_reward = st.reward().map_err(|e| omni_error("omni plan", e))?;
                total_return += f64::from(imagined_reward.unwrap_or(0.0));
                let term = matches!(
                    st.done().map_err(|e| omni_error("omni plan", e))?,
                    Some(DoneFlag::Terminated | DoneFlag::Truncated)
                );
                ("imagined_reward", json!(imagined_reward), term, String::new())
            }
        };

        let mut dec = json!({
            "event": "decision",
            "step": step_idx,
            "best_action": res.best_action,
            "action_desc": action_desc,
            "expected_return": res.expected_return,
            "survival_prob": res.survival_prob,
            "branches_evaluated": res.branches_evaluated,
            "imagined_steps": res.imagined_steps,
            "plan_ms": plan_ms,
        });
        dec[reward_field] = reward_val;
        out.record(&dec);
        out.human(format!(
            "  step {:>3}  action={action_desc}  expected={:+.3}{human_rew}  branches={}  {plan_ms:.2} ms",
            step_idx, res.expected_return, res.branches_evaluated
        ));
        decisions.push(dec);
        if terminated {
            break;
        }
    }

    let n = decisions.len().max(1) as f64;
    let mean_plan_ms = total_planning_ms / n;
    let plan_hz = if mean_plan_ms > 0.0 { 1000.0 / mean_plan_ms } else { 0.0 };
    let secs = t_all.elapsed().as_secs_f64();
    let best_action = decisions.first().and_then(|d| d.get("best_action")).cloned();
    let best_action_desc = decisions.first().and_then(|d| d.get("action_desc")).cloned();

    out.record(&json!({
        "event": "done",
        "model": json::path(&args.model),
        "vae": args.vae.as_deref().map(json::path),
        "latent_space": meta.model.latent_space,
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
    }));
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
    if let Some(ref vae) = args.vae {
        check_non_empty_path("--vae", vae)?;
    }
    if let Some(ref policy) = args.policy {
        check_non_empty_path("--policy", policy)?;
    }
    check_pos("--horizon", args.horizon as u64)?;
    check_pos("--steps", args.steps as u64)?;
    for (flag, opt) in [
        ("--samples", args.samples),
        ("--beam-width", args.beam_width),
        ("--iterations", args.iterations),
        ("--elites", args.elites),
        ("--denoise-steps", args.denoise_steps),
    ] {
        if let Some(v) = opt {
            check_pos(flag, v as u64)?;
        }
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
    check_unit_f32("--policy-prior-fraction", args.policy_prior_fraction)?;
    check_non_neg_f32("--policy-prior-weight", args.policy_prior_weight)?;
    check_unit_f32("--conf", args.conf)?;
    check_unit_f32("--iou", args.iou)?;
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
    let terminal_penalty = args.terminal_penalty + extra_terminal_penalty;
    if !(terminal_penalty as f32).is_finite() || terminal_penalty < 0.0 {
        return Err(invalid_config(format!("effective terminal penalty `{terminal_penalty}` is invalid")));
    }
    let mut cfg = build_planner_config_common(
        strategy_arg.to_planner_kind(),
        action_space,
        args.horizon,
        args.samples,
        args.beam_width,
        4,
        args.iterations,
        args.elites,
        args.discount,
        terminal_penalty,
        args.seed,
    );
    cfg.survival_weighting = true;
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

    let (mut planner_objectives, mut wire_specs) = (Vec::new(), Vec::new());
    let (mut extra_terminal_penalty, mut has_survive) = (0.0f64, false);

    for raw in specs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(invalid_config("--objective spec must not be empty"));
        }
        let parts: Vec<&str> = trimmed.split(':').map(str::trim).collect();
        let kind = parts[0].to_ascii_lowercase().replace('_', "-");
        let obj = match kind.as_str() {
            "neural-reward" => OmniPlanObjective::NeuralReward {
                weight: match parts.as_slice() {
                    [_] => 1.0f32,
                    [_, w] => parse_finite_f32(w, raw, "weight")?,
                    _ => return Err(bad_objective(raw, "expected `neural-reward[:weight]`")),
                },
            },
            "approach" => {
                let (actor, target, weight) = match parts.as_slice() {
                    [_, a, t] => (*a, *t, 1.0f32),
                    [_, a, t, w] => (*a, *t, parse_finite_f32(w, raw, "weight")?),
                    _ => return Err(bad_objective(raw, "expected `approach:<actor>:<target>[:weight]`")),
                };
                OmniPlanObjective::Approach { actor_class: actor.into(), target_class: target.into(), weight }
            }
            "avoid" => {
                let (actor, hazard, min_dist_norm, penalty) = match parts.as_slice() {
                    [_, a, h] => (*a, *h, 0.25f32, 1.0f32),
                    [_, a, h, w] => (*a, *h, 0.25f32, parse_finite_f32(w, raw, "weight")?),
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
                OmniPlanObjective::Avoid {
                    actor_class: actor.into(),
                    hazard_class: hazard.into(),
                    min_dist_norm,
                    penalty,
                }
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
                OmniPlanObjective::AlignAxis {
                    actor_class: actor.into(),
                    target_class: target.into(),
                    axis,
                    weight,
                }
            }
            "keep-visible" => {
                let (class_name, bonus) = match parts.as_slice() {
                    [_, c] => (*c, 1.0f32),
                    [_, c, b] => (*c, parse_finite_f32(b, raw, "bonus")?),
                    _ => return Err(bad_objective(raw, "expected `keep-visible:<class>[:bonus]`")),
                };
                OmniPlanObjective::KeepVisible { class_name: class_name.into(), bonus }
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
                continue;
            }
            _ => {
                return Err(bad_objective(
                    raw,
                    "supported objectives: `neural-reward`, `approach:<actor>:<target>[:weight]`, `avoid:<actor>:<target>[:weight]`, `align-axis:<actor>:<target>:<x|y>[:weight]`, `keep-visible:<class>[:bonus]`, `survive[:weight]`",
                ));
            }
        };
        wire_specs.push(serde_json::to_value(&obj).expect("serializes"));
        planner_objectives.push(obj);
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
        .unwrap();
        assert_eq!((parsed.planner_objectives.len(), parsed.wire_specs.len()), (5, 6));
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
            assert_eq!(parse_objectives(&[bad.into()]).unwrap_err().code, "invalid_config", "{bad}");
        }
    }
}
