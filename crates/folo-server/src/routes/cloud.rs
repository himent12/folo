//! `/api/cloud`: providers, connections, offers and instances.

use axum::extract::State;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use folo_api::{CloudConnectionList, CloudInstanceList, CloudOfferList, CloudProviderList, ConnectCloud};
use serde::Deserialize;

use crate::AppState;
use crate::error::{ApiPath, ApiQuery, Result};

use super::{Path1, St, json};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/cloud/providers",
            get(handler!(sync | s | Ok(CloudProviderList { providers: s.cloud_providers()? }))),
        )
        .route(
            "/cloud/connections",
            get(handler!(json | s | Ok(CloudConnectionList { connections: s.cloud_connections()? })))
                .post(handler!(created |s, r: ConnectCloud| s.connect_cloud(r))),
        )
        .route("/cloud/connections/{id}", delete(handler!(no_content | s, id | s.disconnect_cloud(id))))
        .route("/cloud/connections/{id}/check", post(handler!(json | s, id | s.check_cloud(id))))
        .route("/cloud/connections/{id}/offers", get(cloud_offers))
        .route(
            "/cloud/instances",
            get(handler!(json | s | Ok(CloudInstanceList { instances: s.cloud_instances()? }))),
        )
        .route("/cloud/instances/{id}", delete(handler!(json | s, id | s.terminate_instance(id))))
}

#[derive(Deserialize)]
struct OffersParams {
    #[serde(default)]
    refresh: bool,
}

async fn cloud_offers(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<OffersParams>,
) -> Result<Json<CloudOfferList>> {
    json(&st, move |s| s.cloud_offers(&id, p.refresh)).await
}
