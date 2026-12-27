//! Evaluation and counterfactual action-sensitivity probes against built-in environments.

use folo_data::world::{EnvConfig, create_env};

use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer};
use super::batched::{BatchedCorePool, EnvBatchAccum, evaluate_env_counterfactuals, evaluate_env_episodes};
use super::{WorldEvalConfig, WorldEvalResult};
use crate::config::WorldActionConfig;
use crate::error::Result;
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
    let probe_env = create_env(env_name, env_cfg.clone())?;
    let env_act = WorldActionConfig::from_action_space(&probe_env.action_space())?;
    invalid_if!(
        env_act != engine.model().config().action,
        "evaluate_env: environment `{env_name}` action config {env_act:?} does not match model {:?}",
        engine.model().config().action
    );
    drop(probe_env);

    let mut acc = HorizonAccum::new(cfg.horizon);
    let mut reward_acc = RewardDoneAccum::default();
    let (mut ent_err_sum, mut ent_err_n, mut ent_vis_sum, mut ent_vis_n) = (0.0f64, 0u64, 0.0f64, 0u64);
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
    evaluate_env_episodes(engine, pool.as_mut(), env_name, &env_cfg, cfg, &mut batch_accum)?;
    let (acs_acc, acs_div) = evaluate_env_counterfactuals(engine, pool.as_mut(), env_name, &env_cfg, cfg)?;

    let (step_ms, fps) = timer.summary();
    let report = acc.finish_report(acs_acc, acs_div, step_ms, fps, &reward_acc);
    Ok(WorldEvalResult {
        report,
        episodes_evaluated: cfg.max_episodes,
        mean_centroid_err_px: (ent_err_n > 0).then_some((ent_err_sum / ent_err_n as f64) as f32),
        entity_presence_recall: (ent_vis_n > 0).then_some((ent_vis_sum / ent_vis_n as f64) as f32),
        mean_motion_delta_error: acc.mean_motion_delta_error() as f32,
    })
}
