//! `/api/world/runs*`: creating, stopping, deleting world runs, metrics, rollout filmstrip samples,
//! and live SSE event streaming with lag resync.

use std::convert::Infallible;

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use folo_api::{LogLevel, LogLine, WorldEvent, WorldRunList, WorldTrainConfig};
use futures_util::Stream;
use serde::Deserialize;

use crate::AppState;
use crate::error::{ApiPath, Error, Result};
use crate::routes::{Path1, Path2, St, resync_sse_frames, serve_image, sse_response};
use crate::store::SseFrame;
use crate::util::{rfc3339, unix_now};
use crate::world::WorldRunSseSubscription;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/runs",
            get(handler!(json | s | Ok(WorldRunList { runs: s.worlds()?.list_runs()? })))
                .post(handler!(created |s, r: WorldTrainConfig| s.worlds()?.create_run(r))),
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
}

#[derive(Deserialize)]
struct SamplesParams {
    epoch: Option<u32>,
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

fn lag_warning_frame(dropped: u64) -> SseFrame {
    SseFrame::world(&WorldEvent::Log(LogLine {
        t: rfc3339(unix_now()),
        level: LogLevel::Warn,
        message: format!(
            "client fell behind; {dropped} events dropped (reload /metrics for the full history)"
        ),
    }))
}

fn world_sse_frames(sub: WorldRunSseSubscription) -> impl Stream<Item = SseFrame> + Send {
    let resync = sub.resync;
    resync_sse_frames(sub.initial, sub.stream, move |dropped, rx, pending| {
        let Some(resync_fn) = resync.as_ref() else {
            pending.push_back(lag_warning_frame(dropped));
            return Some(None);
        };
        let (status, new_rx) = resync_fn()?;
        pending.push_back(lag_warning_frame(dropped.saturating_add(rx.len() as u64)));
        pending.push_back(SseFrame::world(&WorldEvent::Status(status)));
        Some(Some(new_rx))
    })
}

async fn run_events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let sub = st.store.worlds()?.subscribe_run_sse(&id)?;
    Ok(sse_response(&st, world_sse_frames(sub)))
}
