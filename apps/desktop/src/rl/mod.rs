//! Reinforcement learning state and actions backing `screens/rl/`:
//! coding-agent environment synthesis (Claude Code, Codex, Antigravity), multi-environment
//! RL training launch, live SSE run monitor, metrics, and trained policies.

mod actions;
mod state;

pub use state::{RL_DIFFICULTY_SPREADS, RL_ENV_COUNTS, RL_PRESETS, RlState, RlTab};

/// Preloads deterministic RL data for `--scenario rl`.
pub(crate) fn preload_scenario(app: &mut crate::app::FoloApp) {
    let api = app.store.api.clone();
    let agents = api.rl_agents();
    if let Ok(list) = &agents {
        app.sync_default_rl_agent(list);
    }
    let bases = api.rl_base_models();
    if let Ok(list) = &bases {
        app.rl.selected_base_id = list.first().map(|m| m.id.clone());
    }
    let envs = api.rl_envs();
    if let Ok(list) = &envs {
        for env in list.iter().take(2) {
            app.rl.selected_env_ids.insert(env.id.clone());
        }
        for env in list {
            if let Ok(bytes) = api.rl_env_preview(&env.id, 42) {
                if let Some(img) =
                    crate::store::world_frame_image(crate::api::ImageData::Encoded(bytes.clone()))
                {
                    app.rl.preview_images.insert(env.id.clone(), img);
                }
                app.rl.previews.insert(env.id.clone(), bytes);
            }
        }
    }
    let runs = api.rl_runs();
    if let Ok(list) = &runs
        && let Some(first) = list.first()
    {
        app.rl.active_run_id = Some(first.id.clone());
        app.rl.active_metrics = api.rl_run_metrics(&first.id).ok();
    }
    let policies = api.rl_policies();
    (app.rl.agents, app.rl.base_models, app.rl.envs, app.rl.runs, app.rl.policies) =
        (agents.into(), bases.into(), envs.into(), runs.into(), policies.into());
}
