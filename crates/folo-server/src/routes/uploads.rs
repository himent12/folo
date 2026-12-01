//! `/api/uploads`: upload sessions in parts.

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use folo_api::{CreateUpload, Upload};

use crate::AppState;
use crate::error::{ApiBytes, ApiJson, ApiPath, Result};
use crate::uploads::MAX_PART_BYTES;

use super::{St, blocking, json};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/uploads", post(create_upload))
        .route(
            "/uploads/{id}",
            get(handler!(json | s, id | s.get_upload(id)))
                .delete(handler!(no_content | s, id | s.delete_upload(id))),
        )
        .route("/uploads/{id}/parts/{n}", put(upload_part).layer(DefaultBodyLimit::max(MAX_PART_BYTES)))
        .route("/uploads/{id}/complete", post(handler!(created | s, id | s.complete_upload(id))))
}

async fn create_upload(State(st): St, ApiJson(req): ApiJson<CreateUpload>) -> Result<Response> {
    let created = blocking(&st, move |s| s.create_upload(req)).await?;
    let status = if created.upload.is_some() { StatusCode::CREATED } else { StatusCode::OK };
    Ok((status, Json(created)).into_response())
}

async fn upload_part(
    State(st): St,
    ApiPath((id, n)): ApiPath<(String, u32)>,
    ApiBytes(bytes): ApiBytes,
) -> Result<Json<Upload>> {
    json(&st, move |s| s.upload_part(&id, n, bytes)).await
}
