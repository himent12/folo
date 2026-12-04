//! `/api/world/models*`: listing, inspecting, evaluating, exporting, downloading weights, and deleting
//! trained world models.

use axum::Router;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use folo_api::{WorldEvalRequest, WorldExportSpec, WorldModelList};

use crate::AppState;
use crate::error::{ApiPath, Result};
use crate::routes::{Path1, St, blocking, serve_weights};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/models", get(handler!(json | s | Ok(WorldModelList { models: s.worlds()?.list_models()? }))))
        .route(
            "/models/{id}",
            get(handler!(json | s, id | s.worlds()?.get_model(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_model(id))),
        )
        .route(
            "/models/{id}/eval",
            post(handler!(json |s, id, r: WorldEvalRequest| s.worlds()?.eval_model(id, r))),
        )
        .route(
            "/models/{id}/export",
            post(handler!(json |s, id, r: WorldExportSpec| s.worlds()?.export_model(id, r))),
        )
        .route("/models/{id}/weights", get(model_weights))
}

async fn model_weights(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    let w = blocking(&st, move |s| s.worlds()?.model_weights(&id)).await?;
    serve_weights(&headers, w).await
}
