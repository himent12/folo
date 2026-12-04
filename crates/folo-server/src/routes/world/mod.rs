//! `/api/world/*` HTTP + SSE route handlers.
//!
//! Files: `mod.rs` (router composition), `datasets.rs` (`/envs`, `/datasets*`), `runs.rs` (`/runs*` + SSE),
//! `models.rs` (`/models*`), and `sessions.rs` (`/sessions*`).

mod datasets;
mod models;
mod runs;
mod sessions;

use axum::Router;

use crate::AppState;

/// Router mounted under `/api/world`.
pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .merge(datasets::routes())
        .merge(runs::routes())
        .merge(models::routes())
        .merge(sessions::routes())
}
