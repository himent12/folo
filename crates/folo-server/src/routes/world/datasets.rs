//! `/api/world/envs` and `/api/world/datasets*`: built-in environments, episode datasets,
//! episode browsing, and PNG frame serving with strong `ETag` and `Cache-Control`.

use axum::Router;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use folo_api::{RegisterWorldDataset, Split, SyntheticWorldDataset, WorldDatasetList, WorldEnvList};
use serde::{Deserialize, Deserializer};

use crate::AppState;
use crate::error::{ApiPath, Result};
use crate::routes::{St, clamp_limit, created, serve_image};
use crate::world::WorldEpisodeQuery;

use super::WorldJson;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/envs", get(handler!(sync | s | Ok(WorldEnvList { envs: s.worlds()?.list_envs()? }))))
        .route(
            "/datasets",
            get(handler!(json | s | Ok(WorldDatasetList { datasets: s.worlds()?.list_datasets()? })))
                .post(register_dataset),
        )
        .route("/datasets/synthetic", post(create_synthetic_dataset))
        .route(
            "/datasets/{id}",
            get(handler!(json | s, id | s.worlds()?.get_dataset(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_dataset(id))),
        )
        .route(
            "/datasets/{id}/episodes",
            get(handler!(json |s, id, ?p: EpisodesParams| s.worlds()?.list_episodes(id, &WorldEpisodeQuery {
                split: p.split,
                offset: p.offset,
                limit: clamp_limit(p.limit),
            }))),
        )
        .route(
            "/datasets/{id}/episodes/{episode_id}",
            get(handler!(json | s, id, ep | s.worlds()?.get_episode(id, ep))),
        )
        .route("/datasets/{id}/episodes/{episode_id}/frames/{i}", get(episode_frame))
}

async fn register_dataset(State(st): St, WorldJson(r): WorldJson<RegisterWorldDataset>) -> Result<Response> {
    created(&st, move |s| s.worlds()?.register_dataset(r)).await
}

async fn create_synthetic_dataset(
    State(st): St,
    WorldJson(r): WorldJson<SyntheticWorldDataset>,
) -> Result<Response> {
    created(&st, move |s| s.worlds()?.create_synthetic_dataset(r)).await
}

#[derive(Deserialize)]
struct EpisodesParams {
    #[serde(default, deserialize_with = "empty_split_as_none")]
    split: Option<Split>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

fn empty_split_as_none<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Option<Split>, D::Error> {
    let opt = Option::<String>::deserialize(d)?;
    match opt.as_deref() {
        None | Some("") => Ok(None),
        Some(s) => serde_json::from_value(serde_json::Value::String(s.to_string()))
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

async fn episode_frame(
    State(st): St,
    ApiPath((id, episode_id, i)): ApiPath<(String, String, u32)>,
    headers: HeaderMap,
) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.worlds()?.episode_frame(&id, &episode_id, i)).await
}
