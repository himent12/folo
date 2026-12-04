//! `/api/world/sessions*`: interactive world rollout sessions (create, inspect, step, reset,
//! counterfactual branching rollout, cached PNG frames, and close).

use axum::Router;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use folo_api::{CreateWorldSession, WorldResetRequest, WorldRolloutRequest, WorldStepRequest};

use crate::AppState;
use crate::error::{ApiPath, Result};
use crate::routes::{Path2, St, serve_image};

/// JSON body cap for session creation/reset (allows base64-encoded PNGs up to 4 MiB decoded).
const MAX_SESSION_INIT_BODY_BYTES: usize = 8 * 1024 * 1024;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/sessions",
            post(handler!(created |s, r: CreateWorldSession| s.worlds()?.create_session(r)))
                .layer(DefaultBodyLimit::max(MAX_SESSION_INIT_BODY_BYTES)),
        )
        .route(
            "/sessions/{id}",
            get(handler!(json | s, id | s.worlds()?.get_session(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_session(id))),
        )
        .route(
            "/sessions/{id}/step",
            post(handler!(json |s, id, r: WorldStepRequest| s.worlds()?.step_session(id, r))),
        )
        .route(
            "/sessions/{id}/reset",
            post(handler!(json |s, id, r: WorldResetRequest| s.worlds()?.reset_session(id, r)))
                .layer(DefaultBodyLimit::max(MAX_SESSION_INIT_BODY_BYTES)),
        )
        .route(
            "/sessions/{id}/rollout",
            post(handler!(json |s, id, r: WorldRolloutRequest| s.worlds()?.rollout_session(id, r))),
        )
        .route("/sessions/{id}/frames/{key}", get(session_frame))
}

async fn session_frame(State(st): St, ApiPath((id, key)): Path2, headers: HeaderMap) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.worlds()?.session_frame(&id, &key)).await
}
