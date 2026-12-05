//! `/api/world/models*`: listing, inspecting, evaluating, exporting, downloading weights, and deleting
//! trained world models.

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{WorldEvalReport, WorldEvalRequest, WorldExportResult, WorldExportSpec, WorldModelList};

use crate::AppState;
use crate::error::{ApiPath, Result};
use crate::routes::{Path1, St, blocking, created, json, serve_weights};
use crate::world::RegisterWorldModel;

use super::WorldJson;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/models",
            get(handler!(json | s | Ok(WorldModelList { models: s.worlds()?.list_models()? })))
                .post(register_model),
        )
        .route(
            "/models/{id}",
            get(handler!(json | s, id | s.worlds()?.get_model(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_model(id))),
        )
        .route("/models/{id}/eval", post(eval_model))
        .route("/models/{id}/export", post(export_model))
        .route("/models/{id}/weights", get(model_weights))
}

async fn register_model(State(st): St, WorldJson(r): WorldJson<RegisterWorldModel>) -> Result<Response> {
    created(&st, move |s| s.worlds()?.register_model(r)).await
}

async fn eval_model(
    State(st): St,
    ApiPath(id): Path1,
    WorldJson(r): WorldJson<WorldEvalRequest>,
) -> Result<Json<WorldEvalReport>> {
    json(&st, move |s| s.worlds()?.eval_model(&id, r)).await
}

async fn export_model(
    State(st): St,
    ApiPath(id): Path1,
    WorldJson(r): WorldJson<WorldExportSpec>,
) -> Result<Json<WorldExportResult>> {
    json(&st, move |s| s.worlds()?.export_model(&id, r)).await
}

async fn model_weights(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    let w = blocking(&st, move |s| s.worlds()?.model_weights(&id)).await?;
    serve_weights(&headers, w).await
}
