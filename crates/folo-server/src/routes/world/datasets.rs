//! `/api/world/envs` and `/api/world/datasets*`: built-in environments, episode datasets,
//! episode browsing, and PNG frame serving with strong `ETag` and `Cache-Control`.

use axum::Router;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use folo_api::{RegisterWorldDataset, Split, SyntheticWorldDataset, WorldDatasetList, WorldEnvList};
use serde::Deserialize;

use crate::AppState;
use crate::error::{ApiPath, Result};
use crate::routes::{St, clamp_limit, serve_image};
use crate::world::WorldEpisodeQuery;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/envs", get(handler!(sync | s | Ok(WorldEnvList { envs: s.worlds()?.list_envs()? }))))
        .route(
            "/datasets",
            get(handler!(json | s | Ok(WorldDatasetList { datasets: s.worlds()?.list_datasets()? })))
                .post(handler!(created |s, r: RegisterWorldDataset| s.worlds()?.register_dataset(r))),
        )
        .route(
            "/datasets/synthetic",
            post(handler!(created |s, r: SyntheticWorldDataset| s.worlds()?.create_synthetic_dataset(r))),
        )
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

#[derive(Deserialize)]
struct EpisodesParams {
    split: Option<Split>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

async fn episode_frame(
    State(st): St,
    ApiPath((id, episode_id, i)): ApiPath<(String, String, u32)>,
    headers: HeaderMap,
) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.worlds()?.episode_frame(&id, &episode_id, i)).await
}
