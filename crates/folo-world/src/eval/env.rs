//! Evaluation and counterfactual action-sensitivity probes against built-in environments.

use folo_data::world::{
    DoneFlag, EnvConfig, Policy, PolicyKind, ScriptedPolicy, create_env, l1, mean_tracking_error,
    track_entities_by_color, visibility_recall,
};
use folo_data::{Rng, mix_seed};

use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer, pair_actions};
use super::batched::{
    BatchedCorePool, EnvBatchAccum, evaluate_env_counterfactuals_batched, evaluate_env_episodes_batched,
};
use super::{WorldEvalConfig, WorldEvalResult};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutEngine;

pub(super) fn evaluate_env<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    env_name: &str,
    env_cfg: EnvConfig,
    cfg: &WorldEvalConfig,
) -> Result<WorldEvalResult> {
    cfg.validate()?;
    env_cfg.validate()?;
    let ctx_len = engine.model().config().context_len;
    let h_steps = cfg.horizon;
    let probe_env = create_env(env_name, env_cfg.clone())?;
    let env_act = WorldActionConfig::from_action_space(&probe_env.action_space())?;
    if env_act != engine.model().config().action {
        return Err(WorldError::Invalid(format!(
            "evaluate_env: environment `{env_name}` action config {env_act:?} does not match model {:?}",
            engine.model().config().action
        )));
    }
    drop(probe_env);

    let mut acc = HorizonAccum::new(h_steps);
    let mut reward_acc = RewardDoneAccum::default();
    let mut ent_err_sum = 0.0f64;
    let mut ent_err_n = 0u64;
    let mut ent_vis_sum = 0.0f64;
    let mut ent_vis_n = 0u64;
    let mut timer = StepTimer::new();

    let mut pool =
        (cfg.eval_batch_size > 1).then(|| BatchedCorePool::new(cfg.sample, engine.plans_enabled()));

    if let Some(ref mut batch_pool) = pool
        && cfg.max_episodes > 1
    {
        let mut batch_accum = EnvBatchAccum {
            acc: &mut acc,
            reward_acc: &mut reward_acc,
            timer: &mut timer,
            ent_err_sum: &mut ent_err_sum,
            ent_err_n: &mut ent_err_n,
            ent_vis_sum: &mut ent_vis_sum,
            ent_vis_n: &mut ent_vis_n,
        };
        evaluate_env_episodes_batched(engine.model(), batch_pool, env_name, &env_cfg, cfg, &mut batch_accum)?;
    } else {
        for ep_idx in 0..cfg.max_episodes {
            let mut env = create_env(env_name, env_cfg.clone())?;
            let space = env.action_space();
            let ep_seed = mix_seed(&[cfg.seed, 0xE7A1_0001, ep_idx as u64]);
            let mut pol_rng = Rng::derive(&[cfg.seed, 0xE7A1_0002, ep_idx as u64]);
            let mut policy = ScriptedPolicy::new(PolicyKind::default());
            policy.reset();

            let init = env.reset(ep_seed);
            let mut ctx_frames = Vec::with_capacity(ctx_len);
            let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
            ctx_frames.push(init.frame);
            let mut cur_info = init.info;
            let mut prefix_terminated = matches!(init.done, DoneFlag::Terminated);
            for _ in 0..ctx_len.saturating_sub(1) {
                let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
                let out = env.step(&a);
                if matches!(out.done, DoneFlag::Terminated) {
                    prefix_terminated = true;
                }
                ctx_actions.push(a);
                ctx_frames.push(out.frame);
                cur_info = out.info;
            }
            let ctx_last = ctx_frames.last().expect("non-empty").clone();
            engine.reset_frames_with_actions(
                &ctx_frames,
                &ctx_actions,
                Some(mix_seed(&[cfg.seed, ep_idx as u64])),
            )?;

            let mut pred_prev = ctx_last.clone();
            let mut gt_prev = ctx_last.clone();
            let mut gt_already_terminated = prefix_terminated;
            for step_i in 0..h_steps {
                let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
                let gt = env.step(&a);
                cur_info = gt.info.clone();

                let t0 = timer.mark();
                let pred = engine.step_with_config(&a, &cfg.sample)?;
                let pred_checked = pred.frame_image_checked()?;
                timer.record(t0);

                if let Some(pred_img) = pred_checked {
                    acc.add_step(step_i, &ctx_last, &pred_prev, &pred_img, &gt_prev, &gt.frame)?;
                    if !gt.info.entities.is_empty() {
                        let tracks =
                            track_entities_by_color(&pred_img, &gt.info.entities, cfg.entity_color_tol);
                        if let Some(err) = mean_tracking_error(&tracks) {
                            ent_err_sum += err as f64;
                            ent_err_n += 1;
                        }
                        ent_vis_sum += visibility_recall(&tracks) as f64;
                        ent_vis_n += 1;
                    }
                    pred_prev = pred_img;
                } else {
                    acc.mark_non_finite(step_i);
                    pred_prev = pred.frame_image()?;
                }
                reward_acc.record(
                    pred.reward()?,
                    gt.reward,
                    pred.done_checked()?,
                    gt.done,
                    gt_already_terminated,
                );
                if matches!(gt.done, DoneFlag::Terminated) {
                    gt_already_terminated = true;
                }

                gt_prev = gt.frame;
            }
        }
    }

    // Counterfactual ACS probes using exact environment `clone_box()` + Common Random Numbers.
    let (acs_acc, acs_div) = if let Some(ref mut batch_pool) = pool {
        evaluate_env_counterfactuals_batched(engine.model(), batch_pool, env_name, &env_cfg, cfg)?
    } else {
        evaluate_env_counterfactuals(engine, env_name, &env_cfg, cfg)?
    };

    let (step_ms, fps) = timer.summary();
    let report = acc.finish_report(acs_acc, acs_div, step_ms, fps, &reward_acc);
    Ok(WorldEvalResult {
        report,
        episodes_evaluated: cfg.max_episodes,
        mean_centroid_err_px: (ent_err_n > 0).then(|| (ent_err_sum / ent_err_n as f64) as f32),
        entity_presence_recall: (ent_vis_n > 0).then(|| (ent_vis_sum / ent_vis_n as f64) as f32),
        mean_motion_delta_error: acc.mean_motion_delta_error() as f32,
    })
}

fn evaluate_env_counterfactuals<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    env_name: &str,
    env_cfg: &EnvConfig,
    cfg: &WorldEvalConfig,
) -> Result<(f32, f32)> {
    if cfg.counterfactual_pairs == 0 {
        return Ok((0.0, 0.0));
    }
    let ctx_len = engine.model().config().context_len;
    let cf_h = cfg.counterfactual_horizon;
    let mut eligible = 0u64;
    let mut matched = 0u64;
    let mut div_sum = 0.0f64;

    for pair_idx in 0..cfg.counterfactual_pairs {
        let mut env = create_env(env_name, env_cfg.clone())?;
        let space = env.action_space();
        let ep_seed = mix_seed(&[cfg.seed, 0xCF01_0001, pair_idx as u64]);
        let mut pol_rng = Rng::derive(&[cfg.seed, 0xCF01_0002, pair_idx as u64]);
        let mut policy = ScriptedPolicy::new(PolicyKind::default());
        policy.reset();

        let init = env.reset(ep_seed);
        let mut ctx_frames = Vec::with_capacity(ctx_len);
        let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
        ctx_frames.push(init.frame);
        let mut cur_info = init.info;
        for _ in 0..ctx_len.saturating_sub(1) {
            let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
            let out = env.step(&a);
            ctx_actions.push(a);
            ctx_frames.push(out.frame);
            cur_info = out.info;
        }

        let (a1, a2) = pair_actions(&space, pair_idx);
        let mut gt_env1 = env.clone_box();
        let mut gt_env2 = env.clone_box();
        let mut gt1 = Vec::with_capacity(cf_h);
        let mut gt2 = Vec::with_capacity(cf_h);
        for _ in 0..cf_h {
            gt1.push(gt_env1.step(&a1).frame);
            gt2.push(gt_env2.step(&a2).frame);
        }

        engine.reset_frames_with_actions(
            &ctx_frames,
            &ctx_actions,
            Some(mix_seed(&[cfg.seed, 0xCF02, pair_idx as u64])),
        )?;
        let branch = engine.fork_state();
        let mut p1 = Vec::with_capacity(cf_h);
        let mut pair_finite = true;
        for _ in 0..cf_h {
            match engine.step_with_config(&a1, &cfg.sample)?.frame_image_checked()? {
                Some(img) => p1.push(img),
                None => {
                    pair_finite = false;
                    break;
                }
            }
        }
        engine.restore_state(branch)?;
        let mut p2 = Vec::with_capacity(cf_h);
        if pair_finite {
            for _ in 0..cf_h {
                match engine.step_with_config(&a2, &cfg.sample)?.frame_image_checked()? {
                    Some(img) => p2.push(img),
                    None => {
                        pair_finite = false;
                        break;
                    }
                }
            }
        }

        let mut gdiv = 0.0;
        for t in 0..cf_h {
            gdiv += l1(&gt1[t], &gt2[t])?;
        }
        if gdiv > 0.0 {
            eligible += 1;
        }
        if pair_finite {
            let (mut l11, mut l22, mut l12, mut l21, mut pdiv) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for t in 0..cf_h {
                l11 += l1(&p1[t], &gt1[t])?;
                l22 += l1(&p2[t], &gt2[t])?;
                l12 += l1(&p1[t], &gt2[t])?;
                l21 += l1(&p2[t], &gt1[t])?;
                pdiv += l1(&p1[t], &p2[t])?;
            }
            div_sum += pdiv / (cf_h as f64);
            if gdiv > 0.0 && (l11 + l22) < (l12 + l21) {
                matched += 1;
            }
        }
    }

    let acc = if eligible > 0 { (matched as f64 / eligible as f64) as f32 } else { 0.0 };
    let div = (div_sum / (cfg.counterfactual_pairs as f64)) as f32;
    Ok((acc, div))
}
