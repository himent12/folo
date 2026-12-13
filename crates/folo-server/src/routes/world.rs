//! `/api/world/*` HTTP + SSE route handlers: environments, datasets, training runs + SSE, models, sessions and RL Lab.

use std::convert::Infallible;

use axum::Router;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use folo_api::{
    CreateWorldSession, RegisterWorldDataset, Split, SyntheticWorldDataset, WorldDatasetList, WorldEnvList,
    WorldEvalRequest, WorldEvent, WorldExportSpec, WorldModelList, WorldResetRequest, WorldRlConfig,
    WorldRolloutRequest, WorldRunList, WorldStepRequest, WorldTrainConfig,
};
use futures_util::Stream;
use serde::{Deserialize, Deserializer, de::DeserializeOwned};

use crate::AppState;
use crate::error::{ApiPath, ApiQuery, Error, Result};
use crate::routes::{
    Path1, Path2, St, blocking, clamp_limit, serve_image, serve_weights, sse_response,
    status_resync_sse_frames,
};
use crate::store::SseFrame;
use crate::world::{RegisterWorldModel, WorldEpisodeQuery, WorldRunSseSubscription};

/// JSON body cap for session creation/reset (allows base64-encoded PNGs up to 4 MiB decoded).
const MAX_SESSION_INIT_BODY_BYTES: usize = 8 * 1024 * 1024;

/// JSON extractor for `/api/world/*` mapping syntax/data deserialization errors to `400 invalid_body`
/// while preserving `413 payload_too_large` and `415 unsupported_media_type`.
pub(super) struct WorldJson<T>(pub(super) T);

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for WorldJson<T> {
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

// A derived struct deserializer also accepts a positional JSON array. Require
// a map at this boundary and keep the normal unknown and duplicate field checks.
struct ExperimentBody(WorldRlConfig);

impl<'de> Deserialize<'de> for ExperimentBody {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Object;
        impl<'de> serde::de::Visitor<'de> for Object {
            type Value = ExperimentBody;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an RL experiment configuration object")
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                WorldRlConfig::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(ExperimentBody)
            }
        }
        d.deserialize_map(Object)
    }
}

#[derive(Deserialize)]
struct StartParams {
    request_id: Option<String>,
}

async fn start_experiment(
    State(st): St,
    ApiQuery(params): ApiQuery<StartParams>,
    WorldJson(ExperimentBody(config)): WorldJson<ExperimentBody>,
) -> Result<Response> {
    super::created(&st, move |store| {
        let worlds = store.worlds()?;
        match params.request_id {
            Some(id) => worlds.start_rl_with_id(config, &id),
            None => worlds.start_rl(config),
        }
    })
    .await
}

/// Router mounted under `/api/world`.
pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/envs", get(handler!(sync | s | Ok(WorldEnvList { envs: s.worlds()?.list_envs()? }))))
        .route("/rl/experiments", post(start_experiment).layer(DefaultBodyLimit::max(1024)))
        .route(
            "/rl/experiments/{id}",
            get(handler!(json | s, id | s.worlds()?.get_rl(id)))
                .delete(handler!(json | s, id | s.worlds()?.cancel_rl(id))),
        )
        .route(
            "/datasets",
            get(handler!(json | s | Ok(WorldDatasetList { datasets: s.worlds()?.list_datasets()? })))
                .post(handler!(created |s, wjson r: RegisterWorldDataset| s.worlds()?.register_dataset(r))),
        )
        .route(
            "/datasets/synthetic",
            post(
                handler!(created |s, wjson r: SyntheticWorldDataset| s.worlds()?.create_synthetic_dataset(r)),
            ),
        )
        .route(
            "/datasets/{id}",
            get(handler!(json | s, id | s.worlds()?.get_dataset(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_dataset(id))),
        )
        .route(
            "/datasets/{id}/episodes",
            get(handler!(json |s, id, ?p: EpisodesParams| s.worlds()?.list_episodes(id, &WorldEpisodeQuery {
                split: p.split, offset: p.offset, limit: clamp_limit(p.limit),
            }))),
        )
        .route(
            "/datasets/{id}/episodes/{episode_id}",
            get(handler!(json | s, id, ep | s.worlds()?.get_episode(id, ep))),
        )
        .route("/datasets/{id}/episodes/{episode_id}/frames/{i}", get(episode_frame))
        .route(
            "/runs",
            get(handler!(json | s | Ok(WorldRunList { runs: s.worlds()?.list_runs()? })))
                .post(handler!(created |s, wjson r: WorldTrainConfig| s.worlds()?.create_run(r))),
        )
        .route(
            "/runs/{id}",
            get(handler!(json | s, id | s.worlds()?.get_run(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_run(id))),
        )
        .route("/runs/{id}/stop", post(handler!(json | s, id | s.worlds()?.stop_run(id))))
        .route("/runs/{id}/metrics", get(handler!(json | s, id | s.worlds()?.run_metrics(id))))
        .route(
            "/runs/{id}/samples",
            get(handler!(json |s, id, ?p: SamplesParams| s.worlds()?.run_samples(id, p.epoch))),
        )
        .route("/runs/{id}/samples/{sample_file}", get(run_sample_png))
        .route("/runs/{id}/events", get(run_events))
        .route(
            "/models",
            get(handler!(json | s | Ok(WorldModelList { models: s.worlds()?.list_models()? })))
                .post(handler!(created |s, wjson r: RegisterWorldModel| s.worlds()?.register_model(r))),
        )
        .route(
            "/models/{id}",
            get(handler!(json | s, id | s.worlds()?.get_model(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_model(id))),
        )
        .route(
            "/models/{id}/eval",
            post(handler!(json |s, id, wjson r: WorldEvalRequest| s.worlds()?.eval_model(id, r))),
        )
        .route(
            "/models/{id}/export",
            post(handler!(json |s, id, wjson r: WorldExportSpec| s.worlds()?.export_model(id, r))),
        )
        .route("/models/{id}/weights", get(model_weights))
        .route(
            "/sessions",
            post(handler!(created |s, wjson r: CreateWorldSession| s.worlds()?.create_session(r)))
                .layer(DefaultBodyLimit::max(MAX_SESSION_INIT_BODY_BYTES)),
        )
        .route(
            "/sessions/{id}",
            get(handler!(json | s, id | s.worlds()?.get_session(id)))
                .delete(handler!(no_content | s, id | s.worlds()?.delete_session(id))),
        )
        .route(
            "/sessions/{id}/step",
            post(handler!(json |s, id, wjson r: WorldStepRequest| s.worlds()?.step_session(id, r))),
        )
        .route(
            "/sessions/{id}/reset",
            post(handler!(json |s, id, wjson r: WorldResetRequest| s.worlds()?.reset_session(id, r)))
                .layer(DefaultBodyLimit::max(MAX_SESSION_INIT_BODY_BYTES)),
        )
        .route(
            "/sessions/{id}/rollout",
            post(handler!(json |s, id, wjson r: WorldRolloutRequest| s.worlds()?.rollout_session(id, r))),
        )
        .route("/sessions/{id}/frames/{key}", get(session_frame))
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
    match Option::<String>::deserialize(d)?.as_deref() {
        None | Some("") => Ok(None),
        Some(s) => serde_json::from_value(serde_json::Value::String(s.to_string()))
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

#[derive(Deserialize)]
struct SamplesParams {
    epoch: Option<u32>,
}

async fn episode_frame(
    State(st): St,
    ApiPath((id, episode_id, i)): ApiPath<(String, String, u32)>,
    headers: HeaderMap,
) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.worlds()?.episode_frame(&id, &episode_id, i)).await
}

async fn run_sample_png(
    State(st): St,
    ApiPath((id, sample_file)): Path2,
    headers: HeaderMap,
) -> Result<Response> {
    let Some(sample_id) = sample_file.strip_suffix(".png") else {
        return Err(Error::new(
            StatusCode::NOT_FOUND,
            "route_not_found",
            format!("no route for GET /api/world/runs/{id}/samples/{sample_file}"),
        )
        .hint("sample filmstrips are served at /api/world/runs/{id}/samples/{sample_id}.png"));
    };
    let sample_id = sample_id.to_string();
    serve_image(&st, &headers, move |s| s.worlds()?.run_sample_png(&id, &sample_id)).await
}

fn world_sse_frames(sub: WorldRunSseSubscription) -> impl Stream<Item = SseFrame> + Send {
    status_resync_sse_frames(
        sub.initial,
        sub.stream,
        sub.resync,
        |l| SseFrame::world(&WorldEvent::Log(l)),
        |s| SseFrame::world(&WorldEvent::Status(s)),
    )
}

async fn run_events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let sub = st.store.worlds()?.subscribe_run_sse(&id)?;
    Ok(sse_response(&st, world_sse_frames(sub)))
}

async fn model_weights(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    let w = blocking(&st, move |s| s.worlds()?.model_weights(&id)).await?;
    serve_weights(&headers, w).await
}

async fn session_frame(State(st): St, ApiPath((id, key)): Path2, headers: HeaderMap) -> Result<Response> {
    serve_image(&st, &headers, move |s| s.worlds()?.session_frame(&id, &key)).await
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_api::{LogLevel, LogLine, RunStatus, StatusEvent, WorldLoss, WorldStep};

    use crate::routes::test_util::verify_sse_lag_resync;
    use crate::world::WorldRunSseResync;

    use super::*;

    #[tokio::test]
    async fn world_run_sse_lag_resyncs_to_live_tail_without_stale_status_transitions() {
        let status = |s| SseFrame::world(&WorldEvent::Status(StatusEvent::new(s, None)));
        let log = |m: &str| {
            SseFrame::world(&WorldEvent::Log(LogLine {
                t: "2026-01-01T00:00:00Z".into(),
                level: LogLevel::Info,
                message: m.into(),
            }))
        };
        let step = |s: u64, l: f32| {
            SseFrame::world(&WorldEvent::Step(WorldStep {
                step: s,
                epoch: 1,
                epochs: 5,
                steps_per_epoch: 10,
                loss: WorldLoss { flow: l, reward: 0.0, done: 0.0, total: l },
                lr: 3e-4,
                samples_per_s: 64.0,
                eta_s: (6 - s) as f64,
            }))
        };
        let frames = verify_sse_lag_resync(
            4,
            status(RunStatus::Running),
            vec![
                step(1, 0.5),
                step(2, 0.4),
                status(RunStatus::Stopping),
                log("final"),
                status(RunStatus::Stopped),
            ],
            log("post-resync"),
            |initial, rx, sub| {
                let resync: WorldRunSseResync =
                    Arc::new(move || Some((StatusEvent::new(RunStatus::Stopped, None), sub.as_ref()?()?)));
                world_sse_frames(WorldRunSseSubscription { initial, stream: rx, resync: Some(resync) })
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["status", "log", "status", "log"]);
        assert!(frames[1].data.contains("5 events dropped"), "{}", frames[1].data);
        assert_eq!(serde_json::from_str::<StatusEvent>(&frames[2].data).unwrap().status, RunStatus::Stopped);
        assert!(frames[3].data.contains("post-resync"));
    }
}
