//! `/api/world/sessions*`: interactive world rollout sessions (create, inspect, step, reset,
//! counterfactual branching rollout, cached PNG frames, and close).

use axum::extract::{DefaultBodyLimit, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{
    CreateWorldSession, WorldResetRequest, WorldRolloutRequest, WorldRolloutResponse, WorldSession,
    WorldStepRequest, WorldStepResponse,
};

use crate::AppState;
use crate::error::{ApiPath, Result};
use crate::routes::{Path1, Path2, St, created, json, serve_image};

use super::WorldJson;

/// JSON body cap for session creation/reset (allows base64-encoded PNGs up to 4 MiB decoded).
const MAX_SESSION_INIT_BODY_BYTES: usize = 8 * 1024 * 1024;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/sessions", post(create_session).layer(DefaultBodyLimit::max(MAX_SESSION_INIT_BODY_BYTES)))
        .route(
            "/sessions/{id}",
            get(handler!(json | s, id | s.worlds()?.get_session(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_session(id))),
        )
        .route("/sessions/{id}/step", post(step_session))
        .route(
            "/sessions/{id}/reset",
            post(reset_session).layer(DefaultBodyLimit::max(MAX_SESSION_INIT_BODY_BYTES)),
        )
        .route("/sessions/{id}/rollout", post(rollout_session))
        .route("/sessions/{id}/frames/{key}", get(session_frame))
}

async fn create_session(State(st): St, WorldJson(r): WorldJson<CreateWorldSession>) -> Result<Response> {
    created(&st, move |s| s.worlds()?.create_session(r)).await
}

async fn step_session(
    State(st): St,
    ApiPath(id): Path1,
    WorldJson(r): WorldJson<WorldStepRequest>,
) -> Result<Json<WorldStepResponse>> {
    json(&st, move |s| s.worlds()?.step_session(&id, r)).await
}

async fn reset_session(
    State(st): St,
    ApiPath(id): Path1,
    WorldJson(r): WorldJson<WorldResetRequest>,
) -> Result<Json<WorldSession>> {
    json(&st, move |s| s.worlds()?.reset_session(&id, r)).await
}

async fn rollout_session(
    State(st): St,
    ApiPath(id): Path1,
    WorldJson(r): WorldJson<WorldRolloutRequest>,
) -> Result<Json<WorldRolloutResponse>> {
    json(&st, move |s| s.worlds()?.rollout_session(&id, r)).await
}

async fn session_frame(State(st): St, ApiPath((id, key)): Path2, headers: HeaderMap) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.worlds()?.session_frame(&id, &key)).await
}
