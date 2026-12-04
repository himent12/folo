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
use crate::routes::{Path1, Path2, St, created, resync_sse_frames, serve_image, sse_response};
use crate::store::SseFrame;
use crate::util::{rfc3339, unix_now};
use crate::world::WorldRunSseSubscription;

use super::WorldJson;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/runs",
            get(handler!(json | s | Ok(WorldRunList { runs: s.worlds()?.list_runs()? }))).post(create_run),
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

async fn create_run(State(st): St, WorldJson(r): WorldJson<WorldTrainConfig>) -> Result<Response> {
    created(&st, move |s| s.worlds()?.create_run(r)).await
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_api::{RunStatus, StatusEvent, WorldLoss, WorldStep};

    use crate::routes::test_util::verify_sse_lag_resync;
    use crate::world::WorldRunSseResync;

    use super::*;

    fn world_step_frame(step: u64, loss: f32) -> SseFrame {
        SseFrame::world(&WorldEvent::Step(WorldStep {
            step,
            epoch: 1,
            epochs: 5,
            steps_per_epoch: 10,
            loss: WorldLoss { flow: loss, reward: 0.0, done: 0.0, total: loss },
            lr: 3e-4,
            samples_per_s: 64.0,
            eta_s: (6 - step) as f64,
        }))
    }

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
        let frames = verify_sse_lag_resync(
            4,
            status(RunStatus::Running),
            vec![
                world_step_frame(1, 0.5),
                world_step_frame(2, 0.4),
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
