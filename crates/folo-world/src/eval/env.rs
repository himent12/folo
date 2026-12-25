//! Evaluation and counterfactual action-sensitivity probes against built-in environments.

use folo_data::mix_seed;
use folo_data::world::{EnvConfig, Policy, create_env};

use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer, pair_actions};
use super::batched::{
    BatchedCorePool, EnvBatchAccum, evaluate_env_counterfactuals_batched, evaluate_env_episodes_batched,
    rollout_gt_counterfactual_pair, score_counterfactual_pair, warmup_env_prefix,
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

    let mut batch_accum = EnvBatchAccum {
        acc: &mut acc,
        reward_acc: &mut reward_acc,
        timer: &mut timer,
        ent_err_sum: &mut ent_err_sum,
        ent_err_n: &mut ent_err_n,
        ent_vis_sum: &mut ent_vis_sum,
        ent_vis_n: &mut ent_vis_n,
    };
    if let Some(ref mut batch_pool) = pool
        && cfg.max_episodes > 1
    {
        evaluate_env_episodes_batched(engine.model(), batch_pool, env_name, &env_cfg, cfg, &mut batch_accum)?;
    } else {
        for ep_idx in 0..cfg.max_episodes {
            let ep_seed = mix_seed(&[cfg.seed, 0xE7A1_0001, ep_idx as u64]);
            let (
                mut env,
                space,
                mut pol_rng,
                mut policy,
                mut cur_info,
                ctx_frames,
                ctx_actions,
                prefix_terminated,
            ) = warmup_env_prefix(
                env_name,
                &env_cfg,
                ep_seed,
                &[cfg.seed, 0xE7A1_0002, ep_idx as u64],
                ctx_len,
            )?;
            let ctx_last = ctx_frames.last().expect("non-empty").clone();
            engine.reset_frames_with_actions(
                &ctx_frames,
                &ctx_actions,
                Some(mix_seed(&[cfg.seed, ep_idx as u64])),
            )?;
            let (mut pred_prev, mut gt_prev, mut gt_term) =
                (ctx_last.clone(), ctx_last.clone(), prefix_terminated);
            for step_i in 0..h_steps {
                let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
                let gt = env.step(&a);
                cur_info = gt.info.clone();
                let t0 = batch_accum.timer.mark();
                let pred = engine.step_with_config(&a, &cfg.sample)?;
                let pred_checked = pred.frame_image_checked()?;
                batch_accum.timer.record(t0);
                let (is_finite, pred_img) = match pred_checked {
                    Some(img) => (true, img),
                    None => (false, pred.frame_image()?),
                };
                batch_accum.record_step(
                    step_i,
                    &ctx_last,
                    &mut pred_prev,
                    &mut gt_prev,
                    &mut gt_term,
                    is_finite,
                    pred_img,
                    gt,
                    pred.reward()?,
                    pred.done_checked()?,
                    cfg.entity_color_tol,
                )?;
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
        mean_centroid_err_px: if ent_err_n > 0 {
            Some((ent_err_sum / ent_err_n as f64) as f32)
        } else {
            None
        },
        entity_presence_recall: if ent_vis_n > 0 {
            Some((ent_vis_sum / ent_vis_n as f64) as f32)
        } else {
            None
        },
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
        let ep_seed = mix_seed(&[cfg.seed, 0xCF01_0001, pair_idx as u64]);
        let (env, space, _, _, _, ctx_frames, ctx_actions, _) = warmup_env_prefix(
            env_name,
            env_cfg,
            ep_seed,
            &[cfg.seed, 0xCF01_0002, pair_idx as u64],
            ctx_len,
        )?;

        let (a1, a2) = pair_actions(&space, pair_idx);
        let (gt1, gt2) = rollout_gt_counterfactual_pair(env.as_ref(), &a1, &a2, cf_h);

        engine.reset_frames_with_actions(
            &ctx_frames,
            &ctx_actions,
            Some(mix_seed(&[cfg.seed, 0xCF02, pair_idx as u64])),
        )?;
        let branch = engine.fork_state();
        let rollout_branch = |eng: &mut RolloutEngine<W>, act| -> Result<Option<Vec<folo_data::Image>>> {
            let mut frames = Vec::with_capacity(cf_h);
            for _ in 0..cf_h {
                match eng.step_with_config(act, &cfg.sample)?.frame_image_checked()? {
                    Some(img) => frames.push(img),
                    None => return Ok(None),
                }
            }
            Ok(Some(frames))
        };
        let p1 = rollout_branch(engine, &a1)?;
        engine.restore_state(branch)?;
        let p2 = if p1.is_some() { rollout_branch(engine, &a2)? } else { None };
        let preds = p1.as_deref().zip(p2.as_deref());
        score_counterfactual_pair(&gt1, &gt2, preds, &mut eligible, &mut matched, &mut div_sum)?;
    }

    let acc = if eligible > 0 { (matched as f64 / eligible as f64) as f32 } else { 0.0 };
    let div = (div_sum / (cfg.counterfactual_pairs as f64)) as f32;
    Ok((acc, div))
}
