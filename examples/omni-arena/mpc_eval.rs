//! Axis 6 — Closed-loop control head-to-head evaluation on real environments:
//! compares:
//! 1. **Omni Imagination RL Actor** (`OmniActorCritic::select_action` — sub-ms reflex!)
//! 2. **Omni Policy-Guided MPC** (`OmniPlanner` + `OmniActorCritic` TD-MPC2 proposals & terminal critic)
//! 3. **Omni Object-Aware MPC** (`OmniPlanner` without policy prior)
//! 4. **World Reward-Only MPC** (standalone `WorldPlanner`)
//! 5. **Random Policy**
//!
//! Evaluated on identical deterministic episode seeds.

use std::time::Instant;

use folo_core::Device;
use folo_core::rng::Rng as CoreRng;
use folo_data::world::{Action, EnvConfig, Policy, PolicyKind, ScriptedPolicy, create_env};
use folo_data::{Rng, mix_seed};
use folo_omni::{FoloOmniModel, OmniActorCritic, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{FlowWorldModel, PlannerConfig, SampleConfig, WorldPlanner};
use serde::Serialize;

use crate::entries::{clone_world_model, omni_objectives_for_env};

fn sync_dev(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        let _ = ctx.sync();
    }
}

/// Aggregated closed-loop control metrics for one policy across `episodes` fixed seeds.
#[derive(Clone, Debug, Serialize)]
pub struct ClosedLoopMetrics {
    pub policy_name: String,
    pub episodes: usize,
    pub mean_return: f64,
    pub mean_survival_steps: f64,
    pub plan_ms_mean: f64,
    pub plan_hz: f64,
}

/// Complete Axis 6 closed-loop comparison across Imagination RL Actor, Policy-Guided MPC,
/// Object-Aware MPC, standalone `WorldPlanner`, and `Random`.
#[derive(Clone, Debug, Serialize)]
pub struct ClosedLoopShowdown {
    pub omni_rl_actor: ClosedLoopMetrics,
    pub omni_policy_mpc: ClosedLoopMetrics,
    pub omni_mpc: ClosedLoopMetrics,
    pub world_mpc: ClosedLoopMetrics,
    pub random: ClosedLoopMetrics,
}

#[allow(clippy::too_many_arguments)]
fn run_episodes<F>(
    policy_name: &str,
    env_name: &str,
    size: u32,
    context_len: usize,
    episodes: usize,
    max_steps: u32,
    seed: u64,
    dev: Device,
    mut choose_action: F,
) -> ClosedLoopMetrics
where
    F: FnMut(&[folo_data::Image], &[Action], &folo_data::world::ActionSpace, usize) -> (Action, f64),
{
    let env_cfg =
        EnvConfig { resolution: [size, size], fps: 15.0, max_steps: max_steps + 8, continuous: Some(false) };
    let warmup = context_len.saturating_sub(1);
    let mut total_return = 0.0f64;
    let mut total_steps = 0.0f64;
    let mut total_plan_ms = 0.0f64;
    let mut total_plan_calls = 0u64;

    for ep_idx in 0..episodes {
        let mut env = create_env(env_name, env_cfg.clone()).expect("create_env");
        let space = env.action_space();
        let ep_seed = mix_seed(&[seed, 0x0A16_C105, ep_idx as u64]);
        let mut warm_rng = Rng::derive(&[seed, 0x0A16_AA01, ep_idx as u64]);
        let mut warm_pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.2 });
        warm_pol.reset();

        let init = env.reset(ep_seed);
        let mut frames = Vec::with_capacity(max_steps as usize + 4);
        let mut actions = Vec::with_capacity(max_steps as usize + 4);
        frames.push(init.frame);
        let mut cur_info = init.info;
        let mut cur_done = init.done;

        for _ in 0..warmup {
            if cur_done.is_done() {
                break;
            }
            let a = warm_pol.act(env_name, &space, &cur_info, &mut warm_rng);
            let out = env.step(&a);
            actions.push(a);
            frames.push(out.frame);
            cur_info = out.info;
            cur_done = out.done;
        }

        let mut ep_ret = 0.0f64;
        let mut ep_steps = 0usize;
        for _ in 0..max_steps {
            if cur_done.is_done() {
                break;
            }
            let f_start = frames.len().saturating_sub(context_len);
            let a_start = actions.len().saturating_sub(context_len.saturating_sub(1));
            let (act, ms) = choose_action(&frames[f_start..], &actions[a_start..], &space, ep_idx);
            let out = env.step(&act);
            ep_ret += f64::from(out.reward);
            ep_steps += 1;
            total_plan_ms += ms;
            total_plan_calls += 1;
            actions.push(act);
            frames.push(out.frame);
            cur_done = out.done;
        }
        total_return += ep_ret;
        total_steps += ep_steps as f64;
    }

    sync_dev(dev);
    let mean_return = total_return / (episodes.max(1) as f64);
    let mean_survival_steps = total_steps / (episodes.max(1) as f64);
    let plan_ms_mean = if total_plan_calls > 0 { total_plan_ms / (total_plan_calls as f64) } else { 0.0 };
    let plan_hz = if plan_ms_mean > 0.0 { 1000.0 / plan_ms_mean } else { 0.0 };

    ClosedLoopMetrics {
        policy_name: policy_name.to_string(),
        episodes,
        mean_return,
        mean_survival_steps,
        plan_ms_mean,
        plan_hz,
    }
}

/// Evaluate all 5 Axis 6 closed-loop controllers on `episodes` deterministic rollouts.
#[allow(clippy::too_many_arguments)]
pub fn run_closed_loop_showdown(
    env_name: &str,
    size: u32,
    context_len: usize,
    episodes: usize,
    max_steps: u32,
    seed: u64,
    sample_cfg: SampleConfig,
    planner_cfg: &PlannerConfig,
    omni_model: &FoloOmniModel,
    actor_critic: OmniActorCritic,
    world_model: &FlowWorldModel,
) -> ClosedLoopShowdown {
    let probe_env = create_env(
        env_name,
        EnvConfig { resolution: [size, size], fps: 15.0, max_steps: 16, continuous: Some(false) },
    )
    .expect("probe env");
    let action_space = probe_env.action_space();
    let dev = omni_model.device();
    let det_sample = sample_cfg.with_deterministic_init(true);
    let objectives = omni_objectives_for_env(env_name);
    let nms = NmsConfig { conf: 0.25, iou: 0.50, ..NmsConfig::default() };

    // 1. Omni Imagination RL Actor (`OmniActorCritic::select_action`, sub-ms reflex)
    let mut rl_engine = OmniRolloutEngine::new(
        omni_model.clone_weights().expect("clone omni for rl eval"),
        det_sample,
        seed ^ 0x524C_E7A1,
    )
    .expect("OmniRolloutEngine::new");
    let mut rl_rng = CoreRng::seed(seed ^ 0x524C_AC70);
    let omni_rl_actor = run_episodes(
        "Omni Imagination RL Actor",
        env_name,
        size,
        context_len,
        episodes,
        max_steps,
        seed,
        dev,
        |frames, actions, space, ep_idx| {
            sync_dev(dev);
            let t0 = Instant::now();
            rl_engine
                .reset_frames_with_actions(frames, actions, Some(seed ^ (ep_idx as u64)))
                .expect("reset_frames_with_actions");
            let act = actor_critic
                .select_action(rl_engine.omni_model(), rl_engine.state(), space, true, &mut rl_rng)
                .expect("select_action");
            sync_dev(dev);
            (act, t0.elapsed().as_secs_f64() * 1000.0)
        },
    );

    // 2. Omni Policy-Guided MPC (`OmniPlanner` + SOTA GeoSpatial/Q-Critic `OmniActorCritic` + Fast FuturePyramid Reuse)
    let pg_cfg = OmniPlannerConfig::new(planner_cfg.clone(), objectives.clone())
        .with_nms(nms.clone())
        .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA)
        .with_policy_prior_fraction(0.25)
        .with_policy_prior_weight(0.15)
        .with_fast_future_prior(true)
        .with_fast_future_rl_features(true);
    let mut pg_planner = OmniPlanner::new(
        omni_model.clone_weights().expect("clone omni for policy-guided mpc"),
        det_sample,
        action_space.clone(),
        pg_cfg,
    )
    .expect("OmniPlanner::new")
    .with_actor_critic(actor_critic)
    .expect("with_actor_critic");
    let mut last_pg_ep = usize::MAX;
    let omni_policy_mpc = run_episodes(
        "Omni Policy-Guided MPC",
        env_name,
        size,
        context_len,
        episodes,
        max_steps,
        seed,
        dev,
        |frames, actions, _, ep_idx| {
            if ep_idx != last_pg_ep {
                pg_planner.reset_warm_start();
                last_pg_ep = ep_idx;
            }
            sync_dev(dev);
            let t0 = Instant::now();
            let res = pg_planner
                .plan_from_context_frames_with_actions(frames, actions)
                .expect("policy-guided plan");
            sync_dev(dev);
            (res.best_action, t0.elapsed().as_secs_f64() * 1000.0)
        },
    );

    // 3. Omni Object-Aware MPC (`OmniPlanner` without policy prior, with Fast FuturePyramid Reuse)
    let ocfg = OmniPlannerConfig::new(planner_cfg.clone(), objectives)
        .with_nms(nms)
        .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA)
        .with_fast_future_prior(true);
    let mut omni_planner = OmniPlanner::new(
        omni_model.clone_weights().expect("clone omni"),
        det_sample,
        action_space.clone(),
        ocfg,
    )
    .expect("OmniPlanner::new");
    let mut last_omni_ep = usize::MAX;
    let omni_mpc = run_episodes(
        "Omni Object-Aware MPC",
        env_name,
        size,
        context_len,
        episodes,
        max_steps,
        seed,
        dev,
        |frames, actions, _, ep_idx| {
            if ep_idx != last_omni_ep {
                omni_planner.reset_warm_start();
                last_omni_ep = ep_idx;
            }
            sync_dev(dev);
            let t0 = Instant::now();
            let res = omni_planner.plan_from_context_frames_with_actions(frames, actions).expect("omni plan");
            sync_dev(dev);
            (res.best_action, t0.elapsed().as_secs_f64() * 1000.0)
        },
    );

    // 4. Standalone WorldPlanner (Reward-only MPC)
    let mut world_planner = WorldPlanner::new(
        clone_world_model(world_model).expect("clone world"),
        det_sample,
        action_space,
        planner_cfg.clone(),
    )
    .expect("WorldPlanner::new");
    let mut last_world_ep = usize::MAX;
    let world_mpc = run_episodes(
        "World Reward-Only MPC",
        env_name,
        size,
        context_len,
        episodes,
        max_steps,
        seed,
        dev,
        |frames, actions, _, ep_idx| {
            if ep_idx != last_world_ep {
                world_planner.reset_warm_start();
                last_world_ep = ep_idx;
            }
            sync_dev(dev);
            let t0 = Instant::now();
            let res =
                world_planner.plan_from_context_frames_with_actions(frames, actions).expect("world plan");
            sync_dev(dev);
            (res.best_action, t0.elapsed().as_secs_f64() * 1000.0)
        },
    );

    // 5. Random Policy
    let mut rand_rng = Rng::derive(&[seed, 0x0A16_0BAD]);
    let random = run_episodes(
        "Random Policy",
        env_name,
        size,
        context_len,
        episodes,
        max_steps,
        seed,
        Device::Cpu,
        |_, _, space, _| {
            let n = space.size();
            let idx = rand_rng.below(n) as u32;
            (Action::Discrete(idx), 0.001)
        },
    );

    ClosedLoopShowdown { omni_rl_actor, omni_policy_mpc, omni_mpc, world_mpc, random }
}
