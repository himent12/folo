//! Deterministic tests for the `wasm32`-clean GPU MPC Planner Suite
//! (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`).

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod edge_cases;
mod lane_packing;

use common::*;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BranchScoreContext, LatentFlowWorldModel, PlanResult, PlannerConfig, Result, TrajectoryAccumulator,
    WorldModel, WorldPlanner, WorldVae, WorldVaeConfig, symlog_f32,
};

/// Optimal discrete combo `[2, 1, 3]` (`+2 -> +4 -> +8`); action `0` at step 0 is a deadly trap.
fn discrete_world(emit_heads: bool) -> impl WorldModel {
    FnWorldModel::new(tiny_cfg(8, 1, 4).with_reward_done(emit_heads), move |x_t, context, _, _, action| {
        let (b, c, h, w) = context.dims4()?;
        let (ctx_vals, acts, plane) = (f32s(context), action.to_vec::<u32>()?, h * w);
        let stride = c * plane;
        let (mut next, mut rews, mut dones) =
            (vec![0.0f32; b * stride], Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for (bi, &act) in acts.iter().enumerate().take(b) {
            let base = bi * stride;
            let (step_idx, combo, trapped) = (
                (ctx_vals[base] * 10.0).round() as i32,
                (ctx_vals[base + plane] * 10.0).round() as i32,
                ctx_vals[base + 2 * plane] > 0.5,
            );
            let (nc, nt, rew, dp) = if trapped {
                (0, true, 50.0, 0.0)
            } else if step_idx == 0 && act == 0 {
                (0, true, 1.0, 0.99)
            } else if step_idx == 0 && act == 2 {
                (1, false, 2.0, 0.0)
            } else if step_idx == 1 && combo == 1 && act == 1 {
                (2, false, 4.0, 0.0)
            } else if step_idx == 2 && combo == 2 && act == 3 {
                (3, false, 8.0, 0.0)
            } else if act == 2 {
                (combo, false, 0.25, 0.0)
            } else {
                (0, false, -0.1, 0.0)
            };
            next[base..base + plane].fill(((step_idx + 1).clamp(0, 9) as f32) * 0.1);
            next[base + plane..base + 2 * plane].fill((nc.clamp(0, 9) as f32) * 0.1);
            next[base + 2 * plane..base + 3 * plane].fill(if nt { 1.0 } else { 0.0 });
            rews.push(symlog_f32(rew));
            dones.extend_from_slice(&[0.0, done_logit(dp, 15.0)]);
        }
        step_world_velocity(x_t, [b, c, h, w], next, emit_heads.then_some(rews), emit_heads.then_some(dones))
    })
}

/// 2-D continuous mock with step-dependent quadratic peaks and a hazard corner (`u0 < -0.65 && u1 < -0.65`).
fn continuous_world() -> impl WorldModel {
    const TARGETS: [[f32; 2]; 3] = [[0.75, -0.55], [-0.45, 0.80], [0.55, 0.60]];
    FnWorldModel::new(tiny_cont_cfg(8, 1, 2).with_reward_done(true), |x_t, context, _, _, action| {
        let (b, c, h, w) = context.dims4()?;
        let (ctx_vals, act_vals, plane) = (f32s(context), f32s(action), h * w);
        let stride = c * plane;
        let (mut next, mut rews, mut dones) =
            (vec![0.0f32; b * stride], Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for bi in 0..b {
            let base = bi * stride;
            let step_idx = ((ctx_vals[base] * 10.0).round() as usize).min(9);
            let (u0, u1) = (act_vals[bi * 2], act_vals[bi * 2 + 1]);
            let [tx, ty] = TARGETS[step_idx % TARGETS.len()];
            let hazard = u0 < -0.65 && u1 < -0.65;
            let reward = if hazard { 0.0 } else { 3.0 - 2.5 * ((u0 - tx).powi(2) + (u1 - ty).powi(2)) };
            next[base..base + plane].fill(((step_idx + 1).min(9) as f32) * 0.1);
            rews.push(symlog_f32(reward));
            dones.extend_from_slice(&[0.0, done_logit(if hazard { 0.99 } else { 0.0 }, 15.0)]);
        }
        step_world_velocity(x_t, [b, c, h, w], next, Some(rews), Some(dones))
    })
}

pub(crate) fn zero_rollout_state<W: WorldModel>(model: W) -> folo_world::RolloutState {
    zero_rollout_state_for(model, 8, 42)
}

pub(crate) fn mk_planner<W: WorldModel>(
    model: W,
    space: &folo_data::world::ActionSpace,
    cfg: PlannerConfig,
) -> WorldPlanner<W> {
    WorldPlanner::new(model, euler(1), space.clone(), cfg).unwrap()
}

/// Build a [`WorldPlanner`] backed by a [`BatchedRolloutEngine`] with fixed `batch` width and `seed`.
pub(crate) fn from_batched<W: WorldModel>(
    model: W,
    batch: usize,
    seed: u64,
    space: &folo_data::world::ActionSpace,
    cfg: PlannerConfig,
) -> WorldPlanner<W> {
    WorldPlanner::from_engine(batched_e(model, euler(1), batch, seed), space.clone(), cfg).unwrap()
}

pub(crate) fn plan_state<W: WorldModel>(
    model: W,
    space: &folo_data::world::ActionSpace,
    cfg: PlannerConfig,
    root: &folo_world::RolloutState,
) -> PlanResult {
    mk_planner(model, space, cfg).plan_from_state(root).unwrap()
}

#[test]
fn survival_weighted_scoring_and_accumulator_math() {
    let mut acc = TrajectoryAccumulator::new(3, 0.9, 10.0, true);
    acc.accumulate_values(0, &[1.0, 2.0, 1.0], &[1.0, 0.0, 0.5]).unwrap();
    acc.accumulate_values(1, &[100.0, 3.0, 4.0], &[0.0, 0.0, 0.2]).unwrap();
    let (rets, survs) = acc.finish().unwrap();
    assert!(
        (rets[0] + 9.0).abs() < 1e-5
            && survs[0] == 0.0
            && (rets[1] - 4.7).abs() < 1e-5
            && survs[1] == 1.0
            && (rets[2] + 3.1).abs() < 1e-5
            && (survs[2] - 0.4).abs() < 1e-5
    );

    let mut unwt = TrajectoryAccumulator::new(1, 0.9, 10.0, false);
    unwt.accumulate_values(0, &[1.0], &[1.0]).unwrap();
    unwt.accumulate_values(1, &[100.0], &[0.0]).unwrap();
    let (ur, us) = unwt.finish().unwrap();
    assert_abs_lt(ur[0], 81.0, 1e-4, "unwt ret");
    assert_eq!(us[0], 0.0);
}

#[test]
fn discrete_and_continuous_planners_find_optimal_actions_warm_start_and_custom_scorer() {
    let (d_space, c_space) = (discrete_space(4), continuous_space(2));
    let (root_d, root_c) = (zero_rollout_state(discrete_world(true)), zero_rollout_state(continuous_world()));
    let (expected_opt, expected_opt_ret) = (disc_acts(&[2, 1, 3]), 2.0 + 0.95 * 4.0 + 0.95 * 0.95 * 8.0);
    let tune =
        |c: PlannerConfig, seed: u64| c.with_discount(0.95).with_terminal_penalty(10.0).with_seed(seed);

    for (name, cfg) in [
        ("Exhaustive", tune(PlannerConfig::exhaustive(3), 7)),
        ("BeamSearch", tune(PlannerConfig::beam_search(3, 4), 7)),
        ("Cem", tune(PlannerConfig::cem(3, 48, 8, 4), 7)),
        ("Mppi", tune(PlannerConfig::mppi(3, 64, 0.5).with_iterations(3), 7)),
    ] {
        let res = plan_state(discrete_world(true), &d_space, cfg.clone(), &root_d);
        assert_eq!((&res.action_sequence, &res.best_action), (&expected_opt, &Action::Discrete(2)), "{name}");
        assert!(res.survival_prob > 0.99 && res.branches_evaluated > 0 && res.imagined_steps > 0);
        assert_abs_lt(res.expected_return, expected_opt_ret, 1e-3, name);
        assert_eq!(res, plan_state(discrete_world(true), &d_space, cfg, &root_d), "{name} determinism");
    }

    for (name, cfg, max_err) in [
        (
            "BeamSearch",
            tune(PlannerConfig::beam_search(3, 6).with_continuous_branch_factor(16).with_std(0.7, 0.05), 11),
            0.65,
        ),
        ("Cem", tune(PlannerConfig::cem(3, 48, 8, 5).with_std(0.7, 0.05), 11), 0.30),
        ("Mppi", tune(PlannerConfig::mppi(3, 64, 0.5).with_iterations(4).with_std(0.7, 0.05), 11), 0.30),
    ] {
        let res = plan_state(continuous_world(), &c_space, cfg, &root_c);
        assert!(
            res.action_sequence.len() == 3
                && res.action_sequence.iter().all(|a| c_space.contains(a))
                && res.survival_prob > 0.95
                && res.expected_return > 6.5,
            "{name}"
        );
        let u = res.best_action.as_continuous().unwrap();
        assert!(((u[0] - 0.75).powi(2) + (u[1] + 0.55).powi(2)).sqrt() < max_err, "{name}: {u:?}");
    }

    // Warm start advance/reset/config-change & auto-advance parity.
    let mut cem = mk_planner(
        discrete_world(true),
        &d_space,
        PlannerConfig::cem(3, 48, 8, 4).with_terminal_penalty(10.0).with_seed(19),
    );
    assert!(cem.warm_start_sequence().is_none());
    let r1 = cem.plan_from_state(&root_d).unwrap();
    let ws0 = cem.warm_start_sequence().unwrap();
    assert_eq!(ws0, expected_opt);
    cem.advance_warm_start();
    assert_eq!(cem.warm_start_sequence().unwrap(), vec![ws0[1].clone(), ws0[2].clone(), Action::Discrete(0)]);
    cem.reset_warm_start();
    assert!(cem.warm_start_sequence().is_none() && r1 == cem.plan_from_state(&root_d).unwrap());
    cem.set_config(PlannerConfig::cem(3, 48, 8, 4).with_action_repeat(2)).unwrap();
    assert!(cem.warm_start_sequence().is_none());

    let mcfg = PlannerConfig::mppi(3, 32, 0.5).with_iterations(2).with_seed(23);
    let (mut m_auto, mut m_exp) = (
        mk_planner(continuous_world(), &c_space, mcfg.clone()),
        mk_planner(continuous_world(), &c_space, mcfg),
    );
    assert_eq!(m_auto.plan_from_state(&root_c).unwrap(), m_exp.plan_from_state(&root_c).unwrap());
    m_exp.advance_warm_start();
    assert_eq!(m_auto.plan_from_state(&root_c).unwrap(), m_exp.plan_from_state(&root_c).unwrap());

    // Custom scorer + action_repeat on model without reward/done heads.
    let root_no_head = zero_rollout_state(discrete_world(false));
    let mut plain =
        mk_planner(discrete_world(false), &d_space, PlannerConfig::exhaustive(2).with_action_repeat(2));
    let pres = plain.plan_from_state(&root_no_head).unwrap();
    assert_eq!(
        (pres.expected_return, pres.survival_prob, pres.branches_evaluated, pres.imagined_steps),
        (0.0, 1.0, 16, 64)
    );
    let mut scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        assert!(ctx.step.frames.is_none());
        Ok(ctx
            .actions
            .iter()
            .take(ctx.active_branches)
            .map(|a| match a {
                Action::Discrete(3) => (5.0, 0.0),
                Action::Discrete(1) => (1.0, 1.0),
                _ => (0.0, 0.0),
            })
            .unzip())
    };
    let sres = plain.plan_from_state_with_scorer(&root_no_head, &mut scorer).unwrap();
    let g = 0.99f32;
    assert_eq!((sres.action_sequence, sres.survival_prob), (disc_acts(&[3, 3]), 1.0));
    assert_abs_lt(sres.expected_return, 5.0 * (1.0 + g + g * g + g.powi(3)), 1e-3, "custom scorer");
}

#[test]
fn real_flow_and_latent_world_models_plan_cpu_and_gpu() {
    let space = discrete_space(3);
    let frames = vec![Image::new(16, 16, [20, 40, 80]), Image::new(16, 16, [40, 80, 120])];
    let mut planner = mk_planner(
        flow_raw(tiny_cfg(16, 2, 3).with_reward_done(true), 1),
        &space,
        PlannerConfig::beam_search(2, 2).with_seed(5),
    );
    let res = planner.plan_from_context_frames(&frames).unwrap();
    assert!(
        res.action_sequence.len() == 2
            && space.contains(&res.best_action)
            && res.expected_return.is_finite()
            && (0.0..=1.0).contains(&res.survival_prob)
    );

    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let mk_latent = |na, fseed, vseed| {
        LatentFlowWorldModel::new(
            flow_raw(tiny_cfg(32, 2, na).with_latent_channels(4).with_reward_done(true), fseed),
            WorldVae::new(vcfg.clone(), &mut Rng::seed(vseed)).unwrap(),
        )
        .unwrap()
    };
    let mut lp = mk_planner(mk_latent(3, 2, 3), &space, PlannerConfig::cem(2, 4, 2, 1).with_seed(9));
    let lat_frames = vec![Image::new(32, 32, [60, 100, 140]), Image::new(32, 32, [70, 110, 150])];
    let mut skipped_decode = false;
    let lres = lp
        .plan_from_context_frames_with_scorer(&lat_frames, &[], &mut |ctx: &BranchScoreContext<'_>| {
            assert!(ctx.step.frames.is_none());
            skipped_decode = true;
            Ok((ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()))
        })
        .unwrap();
    assert!(skipped_decode && space.contains(&lres.best_action) && lres.expected_return.is_finite());

    let Some(dev) = gpu() else { return };
    let mut gmodel = mk_latent(4, 11, 12);
    gmodel.to_device(dev).unwrap();
    gmodel.eval();
    let gspace = discrete_space(4);
    let mut gp = mk_planner(gmodel, &gspace, PlannerConfig::beam_search(3, 2).with_seed(17));
    gp.engine_mut()
        .reset_tensor_broadcast(
            to_dev(&Tensor::randn([1, 8, 8, 8], 0.0, 0.5, &mut Rng::seed(3)), dev),
            Some(17),
        )
        .unwrap();
    let root = gp.engine().state().branch_state(0).unwrap();
    let r1 = gp.plan_from_state(&root).unwrap();
    let before = gp.engine().plan_replays();
    let r2 = gp.plan_from_state(&root).unwrap();
    assert!(
        gspace.contains(&r1.best_action)
            && gspace.contains(&r2.best_action)
            && r1.expected_return.is_finite()
            && r2.expected_return.is_finite()
    );
    assert!(gp.engine().plan_replays() > before, "refusal={:?}", gp.engine().plan_refusal());
}
