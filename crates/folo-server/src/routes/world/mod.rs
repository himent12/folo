//! `/api/world/*` HTTP + SSE route handlers.
//!
//! Files: `mod.rs` (router composition and [`WorldJson`]), `datasets.rs` (`/envs`, `/datasets*`),
//! `runs.rs` (`/runs*` + SSE), `models.rs` (`/models*`), and `sessions.rs` (`/sessions*`).

mod datasets;
mod models;
mod runs;
mod sessions;

use axum::Router;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use serde::de::DeserializeOwned;

use crate::AppState;
use crate::error::{Error, Result};

/// JSON extractor for `/api/world/*` that maps both syntax and data deserialization errors to
/// `400 invalid_body` (matching `docs/API.md`), while preserving `413 payload_too_large` and
/// `415 unsupported_media_type`.
pub(super) struct WorldJson<T>(pub(super) T);

impl<S, T> FromRequest<S> for WorldJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = Error;

    async fn from_request(req: Request, state: &S) -> Result<Self> {
        match axum::Json::<T>::from_request(req, state).await {
            Ok(axum::Json(v)) => Ok(Self(v)),
            Err(r) => Err(match r {
                JsonRejection::MissingJsonContentType(_) => {
                    Error::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type", r.body_text())
                }
                JsonRejection::BytesRejection(_) if r.status() == StatusCode::PAYLOAD_TOO_LARGE => {
                    Error::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", r.body_text())
                }
                JsonRejection::JsonDataError(_) | JsonRejection::JsonSyntaxError(_) => {
                    Error::new(StatusCode::BAD_REQUEST, "invalid_body", r.body_text())
                }
                other => Error::from(other),
            }),
        }
    }
}

/// Router mounted under `/api/world`.
pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .merge(datasets::routes())
        .merge(runs::routes())
        .merge(models::routes())
        .merge(sessions::routes())
}
