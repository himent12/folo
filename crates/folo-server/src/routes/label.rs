//! `/api/label`: labeling jobs, their images, runs, logs and live events, and exported datasets.

use std::convert::Infallible;

use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{
    CreateLabelJob, ImportLabelImages, LabelAgentList, LabelDatasetRequest, LabelEvent, LabelImagePage,
    LabelImageStatus, LabelImagesAdded, LabelJobList, ReviewLabelImages, RunLogs, StartLabeling,
    UpdateLabelImage, UpdateLabelJob,
};
use futures_util::Stream;
use serde::Deserialize;
use tokio::sync::broadcast;

use crate::AppState;
use crate::error::{ApiJson, ApiPath, ApiQuery, Error, Result};
use crate::label::Labeler;
use crate::store::SseFrame;

use super::datasets::serve_image;
use super::inference::{field_err, is_multipart};
use super::{
    DEFAULT_LOG_LINES, LogsParams, MAX_LOG_LINES, MAX_UPLOAD_BYTES, Path1, Path2, St, ThumbParams, bad_query,
    clamp_thumb, json, page_limit, resync_sse_frames, sse_response,
};

pub(super) fn routes() -> Router<AppState> {
    let base = "/label/jobs";
    Router::new()
        .route(
            "/label/agents",
            get(handler!(json | s | Ok(LabelAgentList { agents: s.labeler()?.agents() }))),
        )
        .route(
            base,
            get(handler!(sync | s | Ok(LabelJobList { jobs: s.labeler()?.list() })))
                .post(handler!(created |s, r: CreateLabelJob| s.labeler()?.create(r))),
        )
        .route(
            "/label/jobs/{id}",
            get(handler!(sync | s, id | s.labeler()?.get(id)))
                .put(handler!(json |s, id, r: UpdateLabelJob| s.labeler()?.update(id, r)))
                .delete(handler!(no_content | s, id | s.labeler()?.delete(id))),
        )
        .route(
            "/label/jobs/{id}/images",
            get(label_images).post(add_label_images).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(
            "/label/jobs/{id}/images/{image_id}",
            get(label_image)
                .put(handler!(json |s, id, i, r: UpdateLabelImage| s.labeler()?.update_image(id, i, r)))
                .delete(handler!(no_content | s, id, i | s.labeler()?.delete_image(id, i))),
        )
        .route(
            "/label/jobs/{id}/start",
            post(handler!(json |s, id, r: StartLabeling| s.labeler()?.start(id, r))),
        )
        .route("/label/jobs/{id}/stop", post(handler!(sync | s, id | s.labeler()?.stop(id))))
        .route(
            "/label/jobs/{id}/review",
            post(handler!(json |s, id, r: ReviewLabelImages| s.labeler()?.review(id, &r))),
        )
        .route("/label/jobs/{id}/events", get(label_events))
        .route("/label/jobs/{id}/logs", get(label_logs))
        .route(
            "/label/jobs/{id}/dataset",
            post(handler!(created |s, id, r: LabelDatasetRequest| s.label_dataset(id, r))),
        )
}

async fn add_label_images(State(st): St, ApiPath(id): Path1, req: Request) -> Result<Json<LabelImagesAdded>> {
    st.store.labeler()?.get(&id)?;
    if !is_multipart(&req) {
        let ApiJson(body) = ApiJson::<ImportLabelImages>::from_request(req, &st).await?;
        return json(&st, move |s| s.labeler()?.add_folder(&id, &body.path)).await;
    }
    let mut mp = Multipart::from_request(req, &st).await?;
    let mut uploads = Vec::new();
    while let Some(field) = mp.next_field().await.map_err(|e| Error::multipart("multipart", e))? {
        if field.name() != Some("image") {
            continue;
        }
        let name = field.file_name().unwrap_or("image").to_string();
        let bytes = field.bytes().await.map_err(|e| Error::multipart("image", e))?.to_vec();
        uploads.push(crate::label::Upload { name, bytes });
    }
    if uploads.is_empty() {
        return Err(field_err("image", "missing (send one `image` file part per image)"));
    }
    json(&st, move |s| s.labeler()?.add_uploads(&id, uploads)).await
}

#[derive(Deserialize)]
struct LabelImagesParams {
    status: Option<String>,
    reviewed: Option<bool>,
    ids: Option<String>,
    path: Option<String>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

async fn label_images(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<LabelImagesParams>,
) -> Result<Json<LabelImagePage>> {
    let status = p
        .status
        .as_deref()
        .map(|s| {
            LabelImageStatus::parse(s).ok_or_else(|| {
                bad_query(format!("unknown image status '{s}'"))
                    .hint("status is one of pending, labeling, labeled, failed")
            })
        })
        .transpose()?;
    let ids =
        p.ids.map(|ids| ids.split(',').map(str::trim).filter(|i| !i.is_empty()).map(String::from).collect());
    let q = crate::label::LabelImageQuery {
        status,
        reviewed: p.reviewed,
        ids,
        path: p.path.map(std::path::PathBuf::from),
        offset: p.offset,
        limit: page_limit(p.limit),
    };
    if q.path.is_some() {
        return json(&st, move |s| s.labeler()?.query(&id, &q)).await;
    }
    Ok(Json(st.store.labeler()?.query(&id, &q)?))
}

async fn label_image(
    State(st): St,
    ApiPath((id, image_id)): Path2,
    ApiQuery(p): ApiQuery<ThumbParams>,
    headers: HeaderMap,
) -> Result<Response> {
    let thumb = clamp_thumb(p.thumb);
    serve_image(&st, &headers, move |s| s.labeler()?.image(&id, &image_id, thumb)).await
}

async fn label_logs(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<LogsParams>,
) -> Result<Json<RunLogs>> {
    let limit = p.limit.unwrap_or(DEFAULT_LOG_LINES).clamp(1, MAX_LOG_LINES);
    json(&st, move |s| Ok(RunLogs { lines: s.labeler()?.logs(&id, limit)?, total: 0 })).await
}

fn label_sse_frames(
    initial: SseFrame,
    rx: broadcast::Receiver<SseFrame>,
    resync: impl Fn() -> Option<(SseFrame, broadcast::Receiver<SseFrame>)> + Send + 'static,
) -> impl Stream<Item = SseFrame> {
    resync_sse_frames(initial, rx, move |_, _, pending| {
        let (job_frame, new_rx) = resync()?;
        pending.push_back(SseFrame::label(&LabelEvent::Reload));
        pending.push_back(job_frame);
        Some(Some(new_rx))
    })
}

async fn label_events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let (initial, rx, job) = st.store.labeler()?.subscribe_sse(&id)?;
    Ok(sse_response(&st, label_sse_frames(initial, rx, move || Labeler::resync_sse(&job))))
}

#[cfg(test)]
mod tests {
    use folo_api::{LabelCounts, LabelJob, LabelJobStatus, LabelUsage, LogLevel, LogLine};

    use super::*;
    use crate::routes::test_util::{assert_closed, assert_shared_sse, verify_sse_lag_resync};

    fn sample_job(name: &str, labeled: u64) -> LabelJob {
        LabelJob {
            id: "lb_1".into(),
            name: name.into(),
            classes: vec!["cat".into()],
            instructions: String::new(),
            created: "2026-01-01T00:00:00Z".into(),
            status: LabelJobStatus::Idle,
            counts: LabelCounts { images: 2, pending: 2 - labeled, labeled, failed: 0, boxes: labeled },
            run: None,
            usage: LabelUsage::default(),
            dataset_id: None,
        }
    }

    #[tokio::test]
    async fn label_sse_lag_resyncs_to_live_tail_without_stale_buffered_frames() {
        let job = |n, l| SseFrame::label(&LabelEvent::Job(Box::new(sample_job(n, l))));
        let log = |m: &str| {
            SseFrame::label(&LabelEvent::Log(LogLine {
                t: "2026-01-01T00:00:00Z".into(),
                level: LogLevel::Info,
                message: m.into(),
            }))
        };
        let frames = verify_sse_lag_resync(
            2,
            job("before", 0),
            vec![job("mid-1", 1), job("mid-2", 1), log("stale-1"), job("stale-job", 1)],
            log("fresh"),
            |initial, rx, sub| {
                label_sse_frames(initial, rx, move || {
                    Some((
                        SseFrame::label(&LabelEvent::Job(Box::new(sample_job("after", 2)))),
                        sub.as_ref()?()?,
                    ))
                })
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["job", "reload", "job", "log"]);
        let resync: LabelJob = serde_json::from_str(&frames[2].data).unwrap();
        assert_eq!((resync.name.as_str(), resync.counts.labeled), ("after", 2));
        assert!(frames[3].data.contains("fresh"));
    }

    #[tokio::test]
    async fn labeler_subscribe_sse_shares_frames_and_closes_on_delete() {
        let dir = folo_test_support::TestDir::new("label-sse-shared");
        let labeler = Labeler::open(dir.path());
        let job = labeler
            .create(CreateLabelJob {
                name: "cats".into(),
                classes: vec!["cat".into()],
                instructions: String::new(),
                path: None,
            })
            .unwrap();
        let (init, rx1, weak) = labeler.subscribe_sse(&job.id).unwrap();
        let (_, rx2, _) = labeler.subscribe_sse(&job.id).unwrap();
        let (snap, rx3) = Labeler::resync_sse(&weak).expect("alive job resyncs");
        assert_eq!((init.event, snap.event), ("job", "job"));
        let mut rxs = [rx1, rx2, rx3];
        labeler
            .update(
                &job.id,
                UpdateLabelJob { name: Some("cats-v2".into()), classes: None, instructions: None },
            )
            .unwrap();
        assert_shared_sse(&mut rxs, "job", "cats-v2").await;
        labeler.delete(&job.id).unwrap();
        assert!(Labeler::resync_sse(&weak).is_none());
        assert_closed(rxs).await;
    }
}
