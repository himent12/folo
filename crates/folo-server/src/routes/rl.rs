//! `/api/rl/*` HTTP + SSE route handlers: coding agents, base models, procedural RL environments,
//! agent environment generation, preview frames, RL training runs + live SSE, and trained policies.

use std::convert::Infallible;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{
    CreateRlEnvRequest, GenerateRlEnvsRequest, LabelAgentList, RegisterRlBaseModel, RlBaseModelList,
    RlEnvDifficulty, RlEnvList, RlEnvSource, RlEvent, RlPolicyList, RlRunConfig, RlRunList,
};
use futures_util::Stream;
use serde::Deserialize;

use crate::AppState;
use crate::error::{ApiQuery, Result};
use crate::rl::{RlEnvFilter, RlRunSseSubscription};
use crate::routes::{
    Path1, St, bad_query, blocking, json, resync_sse_frames, serve_image, serve_weights, sse_response,
};
use crate::store::SseFrame;

/// Router mounted under `/api/rl`.
pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/agents", get(handler!(json | s | Ok(LabelAgentList { agents: s.rl()?.list_agents(s)? }))))
        .route(
            "/base-models",
            get(handler!(json | s | Ok(RlBaseModelList { models: s.rl()?.list_base_models(s)? })))
                .post(handler!(created |s, r: RegisterRlBaseModel| s.rl()?.register_base_model(r))),
        )
        .route(
            "/envs",
            get(list_envs).post(handler!(created |s, r: CreateRlEnvRequest| s.rl()?.create_env(r))),
        )
        .route(
            "/envs/generate",
            post(handler!(created |s, r: GenerateRlEnvsRequest| s.rl()?.generate_envs(s, r))),
        )
        .route(
            "/envs/{id}",
            get(handler!(json | s, id | s.rl()?.get_env(id)))
                .delete(handler!(no_content | s, id | s.rl()?.delete_env(id))),
        )
        .route("/envs/{id}/preview", get(env_preview))
        .route(
            "/runs",
            get(handler!(json | s | Ok(RlRunList { runs: s.rl()?.list_runs()? })))
                .post(handler!(created |s, r: RlRunConfig| s.rl()?.create_run(s, r))),
        )
        .route(
            "/runs/{id}",
            get(handler!(json | s, id | s.rl()?.get_run(id)))
                .delete(handler!(no_content | s, id | s.rl()?.delete_run(id))),
        )
        .route("/runs/{id}/stop", post(handler!(json | s, id | s.rl()?.stop_run(id))))
        .route("/runs/{id}/metrics", get(handler!(json | s, id | s.rl()?.run_metrics(id))))
        .route("/runs/{id}/events", get(run_events))
        .route("/policies", get(handler!(json | s | Ok(RlPolicyList { policies: s.rl()?.list_policies()? }))))
        .route(
            "/policies/{id}",
            get(handler!(json | s, id | s.rl()?.get_policy(id)))
                .delete(handler!(no_content | s, id | s.rl()?.delete_policy(id))),
        )
        .route("/policies/{id}/weights", get(policy_weights))
}

#[derive(Deserialize)]
struct RlEnvsQuery {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    base_model_id: Option<String>,
    #[serde(default)]
    difficulty: Option<String>,
}

async fn list_envs(State(st): St, ApiQuery(q): ApiQuery<RlEnvsQuery>) -> Result<Json<RlEnvList>> {
    let source = q
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            RlEnvSource::parse(s).ok_or_else(|| {
                bad_query(format!("unknown source '{s}'")).hint("source is one of builtin, agent, custom")
            })
        })
        .transpose()?;
    let difficulty = q
        .difficulty
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            RlEnvDifficulty::parse(s).ok_or_else(|| {
                bad_query(format!("unknown difficulty '{s}'"))
                    .hint("difficulty is one of easy, medium, hard, adversarial")
            })
        })
        .transpose()?;
    let base_model_id =
        q.base_model_id.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let filter = RlEnvFilter { source, base_model_id, difficulty };
    json(&st, move |s| Ok(RlEnvList { envs: s.rl()?.list_envs(&filter)? })).await
}

#[derive(Deserialize)]
struct PreviewParams {
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    step: u32,
}

async fn env_preview(
    State(st): St,
    crate::error::ApiPath(id): Path1,
    ApiQuery(params): ApiQuery<PreviewParams>,
    headers: HeaderMap,
) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.rl()?.preview_env(&id, params.seed, params.step)).await
}

fn rl_sse_frames(sub: RlRunSseSubscription) -> impl Stream<Item = SseFrame> + Send {
    let resync = sub.resync;
    resync_sse_frames(sub.initial, sub.stream, move |_dropped, _rx, pending| {
        let resync_fn = resync.as_ref()?;
        let (status, new_rx) = resync_fn()?;
        pending.push_back(SseFrame::rl(&RlEvent::Status(status)));
        Some(Some(new_rx))
    })
}

async fn run_events(
    State(st): St,
    crate::error::ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let sub = st.store.rl()?.subscribe_run_sse(&id)?;
    Ok(sse_response(&st, rl_sse_frames(sub)))
}

async fn policy_weights(
    State(st): St,
    crate::error::ApiPath(id): Path1,
    headers: HeaderMap,
) -> Result<Response> {
    let w = blocking(&st, move |s| s.rl()?.policy_weights(&id)).await?;
    serve_weights(&headers, w).await
}
