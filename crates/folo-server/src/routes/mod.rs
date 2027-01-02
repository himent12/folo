//! HTTP handlers for every endpoint of `docs/API.md`.
//!
//! [`api`] is the `/api` router. Handlers parse the request, call [`Store`] via [`blocking`] (it touches the disk, uses
//! the CPU or waits for a lock that is held while something is written), and turn the answer into JSON, SSE, or bytes;
//! errors leave as [`Error`]. Files by area:
//! - `system`: `/health`, `/system`, `/system/throughput`, `/system/benchmark` (plus [`system::Preparation`]);
//! - `assets`: `/datasets*`, `/models*`, plus shared `serve_image` and `serve_weights`;
//! - `infer`: `/models/{id}/profile`, `/val`, `/predict*`;
//! - `runs`: `/runs*` and `/runs/estimate` with live SSE;
//! - `bench_label`: `/label/*` and `/bench/*` with live SSE;
//! - `world`: `/world/*` (envs, datasets, runs + SSE, models, sessions);
//! - `rl`: `/rl/*` (agents, base models, procedural envs + agent generation + preview, RL runs + SSE, policies);
//! - `ops`: `/healthz`, `/readyz` and `/metrics`, which live outside `/api`;
//! - `large`: serializing and compressing large JSON answers off the async workers;
//! - `mod.rs`: `/uploads*`, `/cloud/*`, shared response/ETag/SSE helpers, and `404`/`405` fallbacks.

macro_rules! handler {
    (@call $k:ident $st:ident, |$s:ident| $b:expr) => {
        crate::routes::$k(&$st, move |$s| $b).await
    };
    (img |$s:ident, $a:ident, $c:ident, $th:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St,
         crate::error::ApiPath(($a, $c)): crate::routes::Path2,
         crate::error::ApiQuery(p): crate::error::ApiQuery<crate::routes::ThumbParams>,
         h: axum::http::HeaderMap| async move {
            let $th = crate::routes::clamp_thumb(p.thumb);
            crate::routes::serve_image(&st, &h, move |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b }).await
        }
    };
    (img2 |$s:ident, $a:ident, $c:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath(($a, $c)): crate::routes::Path2, h: axum::http::HeaderMap| async move {
            crate::routes::serve_image(&st, &h, move |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b }).await
        }
    };
    (img1 |$s:ident, $id:ident, ?$q:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1, crate::error::ApiQuery($q): crate::error::ApiQuery<$t>, h: axum::http::HeaderMap| async move {
            crate::routes::serve_image(&st, &h, move |$s| { let $id: &str = &$id; $b }).await
        }
    };
    (weights |$s:ident, $id:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1, h: axum::http::HeaderMap| async move {
            let w = crate::routes::blocking(&st, move |$s| { let $id: &str = &$id; $b }).await?;
            crate::routes::serve_weights(&h, w).await
        }
    };
    ($k:ident |$s:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St| async move { handler!(@call $k st, |$s| $b) }
    };
    ($k:ident |$s:ident, $id:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1| async move {
            handler!(@call $k st, |$s| { let $id: &str = &$id; $b })
        }
    };
    ($k:ident |$s:ident, $a:ident, $c:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath(($a, $c)): crate::routes::Path2| async move {
            handler!(@call $k st, |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b })
        }
    };
    ($k:ident |$s:ident, wjson $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::routes::world::WorldJson($r): crate::routes::world::WorldJson<$t>| async move {
            handler!(@call $k st, |$s| $b)
        }
    };
    ($k:ident |$s:ident, $id:ident, wjson $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1,
         crate::routes::world::WorldJson($r): crate::routes::world::WorldJson<$t>| async move {
            handler!(@call $k st, |$s| { let $id: &str = &$id; $b })
        }
    };
    ($k:ident |$s:ident, $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiJson($r): crate::error::ApiJson<$t>| async move {
            handler!(@call $k st, |$s| $b)
        }
    };
    ($k:ident |$s:ident, $id:ident, $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1,
         crate::error::ApiJson($r): crate::error::ApiJson<$t>| async move {
            handler!(@call $k st, |$s| { let $id: &str = &$id; $b })
        }
    };
    ($k:ident |$s:ident, $a:ident, $c:ident, $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath(($a, $c)): crate::routes::Path2,
         crate::error::ApiJson($r): crate::error::ApiJson<$t>| async move {
            handler!(@call $k st, |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b })
        }
    };
    ($k:ident |$s:ident, $id:ident, ?$q:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1,
         crate::error::ApiQuery($q): crate::error::ApiQuery<$t>| async move {
            handler!(@call $k st, |$s| { let $id: &str = &$id; $b })
        }
    };
    ($k:ident |$s:ident, $a:ident, $c:ident, ?$q:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath(($a, $c)): crate::routes::Path2,
         crate::error::ApiQuery($q): crate::error::ApiQuery<$t>| async move {
            handler!(@call $k st, |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b })
        }
    };
    ($k:ident |$s:ident, $id:ident, ?$q:ident: $t:ty, $r:ident: $rt:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1,
         crate::error::ApiQuery($q): crate::error::ApiQuery<$t>, crate::error::ApiJson($r): crate::error::ApiJson<$rt>| async move {
            handler!(@call $k st, |$s| { let $id: &str = &$id; $b })
        }
    };
}

mod assets;
mod bench_label;
mod infer;
mod large;
pub(crate) mod ops;
mod rl;
mod runs;
pub(crate) mod system;
mod world;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, OriginalUri, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use folo_api::{CloudConnectionList, CloudInstanceList, CloudProviderList, ConnectCloud, CreateUpload};
use futures_util::{Stream, StreamExt, stream};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::task::JoinHandle;

use crate::AppState;
use crate::error::{ApiBytes, ApiJson, ApiPath, Error, Result};
use crate::store::{SseFrame, Store};
use crate::uploads::MAX_PART_BYTES;

pub(crate) use assets::{serve_image, serve_weights};
pub(crate) use large::{compress_large, compress_slots};

pub(super) type St = State<AppState>;
pub(super) type Path1 = ApiPath<String>;
pub(super) type Path2 = ApiPath<(String, String)>;

/// Largest accepted request body for uploads (`POST /api/predict`, images of a labeling job).
pub const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;
/// Default page size of paginated list endpoints.
pub const DEFAULT_LIMIT: u64 = 100;
/// Maximum page size of paginated list endpoints.
pub const MAX_LIMIT: u64 = 1000;
/// SSE keep-alive comment interval.
pub const KEEP_ALIVE: Duration = Duration::from_secs(15);
/// Chunk size of streamed weights files.
pub const WEIGHTS_CHUNK: usize = 256 * 1024;
/// Default number of lines of `GET /api/runs/{id}/logs`.
pub const DEFAULT_LOG_LINES: usize = 500;
/// Maximum number of lines of `GET /api/runs/{id}/logs`.
pub const MAX_LOG_LINES: usize = 5000;

/// The `/api` router.
pub fn api() -> Router<AppState> {
    Router::new()
        .route("/health", get(system::health))
        .route("/system", get(system::system))
        .route("/system/throughput", get(handler!(json | s | s.throughput())))
        .route("/system/benchmark", post(handler!(json |s, r: folo_api::BenchmarkRequest| s.benchmark(r))))
        .route("/uploads", post(create_upload))
        .route(
            "/uploads/{id}",
            get(handler!(json | s, id | s.get_upload(id)))
                .delete(handler!(no_content | s, id | s.delete_upload(id))),
        )
        .route("/uploads/{id}/parts/{n}", put(upload_part).layer(DefaultBodyLimit::max(MAX_PART_BYTES)))
        .route("/uploads/{id}/complete", post(handler!(created | s, id | s.complete_upload(id))))
        .route(
            "/cloud/providers",
            get(handler!(json | s | Ok(CloudProviderList { providers: s.cloud_providers()? }))),
        )
        .route(
            "/cloud/connections",
            get(handler!(json | s | Ok(CloudConnectionList { connections: s.cloud_connections()? })))
                .post(handler!(created |s, r: ConnectCloud| s.connect_cloud(r))),
        )
        .route("/cloud/connections/{id}", delete(handler!(no_content | s, id | s.disconnect_cloud(id))))
        .route("/cloud/connections/{id}/check", post(handler!(json | s, id | s.check_cloud(id))))
        .route(
            "/cloud/connections/{id}/offers",
            get(handler!(json |s, id, ?p: OffersParams| s.cloud_offers(id, p.refresh))),
        )
        .route(
            "/cloud/instances",
            get(handler!(json | s | Ok(CloudInstanceList { instances: s.cloud_instances()? }))),
        )
        .route("/cloud/instances/{id}", delete(handler!(json | s, id | s.terminate_instance(id))))
        .merge(assets::routes())
        .merge(infer::routes())
        .merge(runs::routes())
        .merge(bench_label::routes())
        .nest("/world", world::routes())
        .nest("/rl", rl::routes())
        .fallback(api_not_found)
        .method_not_allowed_fallback(method_not_allowed)
}

#[derive(Deserialize)]
struct OffersParams {
    #[serde(default)]
    refresh: bool,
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
) -> Result<Response> {
    json(&st, move |s| s.upload_part(&id, n, bytes)).await
}

/// Runs a store call on the blocking pool (stores may read files or burn CPU).
pub(crate) async fn blocking<T: Send + 'static>(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<T> + Send + 'static,
) -> Result<T> {
    let store = st.store.clone();
    on_blocking_pool(move || f(&*store)).await.map_err(|e| Error::internal(format!("task failed: {e}")))?
}

/// `spawn_blocking` in the caller's span, so that what `f` logs names the request it works for.
fn on_blocking_pool<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> JoinHandle<T> {
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || span.in_scope(f))
}

pub(super) async fn json<T: Serialize>(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<T> + Send + 'static,
) -> Result<Response> {
    blocking(st, move |s| f(s).map(large::json_answer)).await
}

pub(super) async fn created<T: Serialize>(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<T> + Send + 'static,
) -> Result<Response> {
    let mut res = json(st, f).await?;
    *res.status_mut() = StatusCode::CREATED;
    Ok(res)
}

pub(super) async fn no_content(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<()> + Send + 'static,
) -> Result<StatusCode> {
    blocking(st, f).await?;
    Ok(StatusCode::NO_CONTENT)
}

crate::util::delegate_methods! {
    pub(super) fn bad_query(msg: impl Into<String>) -> Error => Error::invalid_query(msg);
    pub(super) fn invalid_body(msg: impl Into<String>) -> Error => Error::invalid_body(msg);
    pub(super) fn field_err(name: &str, e: impl std::fmt::Display) -> Error => invalid_body(format!("field `{name}`: {e}"));
    pub(super) fn deserialize_err(e: impl std::fmt::Display) -> Error => Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_body", format!("Failed to deserialize the JSON body into the target type: {e}"));
    pub(super) fn is_multipart(req: &Request) -> bool => req.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"));
    pub(super) fn clamp_thumb(thumb: Option<u32>) -> Option<u32> => thumb.map(|t| t.clamp(16, 2048));
    pub(super) fn clamp_limit(limit: Option<u64>) -> u64 => limit.unwrap_or(DEFAULT_LIMIT).min(MAX_LIMIT);
}

pub(super) fn parse_query_enum<T>(
    raw: Option<&str>,
    what: &str,
    hint: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Option<T>> {
    raw.map(|s| parse(s).ok_or_else(|| bad_query(format!("unknown {what} '{s}'")).hint(hint))).transpose()
}

/// 128-bit SHA-256 ETag over `parts`, formatted as `"<32 hex>"` (strong) or `W/"<32 hex>"` (weak).
pub(super) fn sha256_etag(weak: bool, parts: &[&[u8]]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    let mut out = String::with_capacity(if weak { 36 } else { 34 });
    out.push_str(if weak { "W/\"" } else { "\"" });
    for b in &h.finalize()[..16] {
        let _ = write!(&mut out, "{b:02x}");
    }
    out.push('"');
    out
}

/// Conditional GET response (`412` on failed `If-Match`, `304` on matching `If-None-Match`, else `200`).
pub(super) fn conditional_response(
    headers: &HeaderMap,
    etag: &str,
    cache: &'static str,
    vary_encoding: bool,
    content_type: &'static str,
    body: Vec<u8>,
) -> Response {
    let (etag_val, cc) = (HeaderValue::from_str(etag).expect("ASCII ETag"), HeaderValue::from_static(cache));
    let mut res = if !crate::web::if_match(headers, etag) {
        (
            StatusCode::PRECONDITION_FAILED,
            [(header::ETAG, etag_val), (header::CACHE_CONTROL, HeaderValue::from_static("no-store"))],
        )
            .into_response()
    } else if crate::web::if_none_match(headers, etag) == Some(true) {
        (StatusCode::NOT_MODIFIED, [(header::ETAG, etag_val), (header::CACHE_CONTROL, cc)]).into_response()
    } else {
        (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, HeaderValue::from_static(content_type)),
                (header::CACHE_CONTROL, cc),
                (header::ETAG, etag_val),
            ],
            body,
        )
            .into_response()
    };
    if vary_encoding {
        res.headers_mut().insert(header::VARY, HeaderValue::from_static("accept-encoding"));
    }
    res
}

/// Streams `initial` then live frames from `rx`, calling `on_lag` on broadcast lag to enqueue recovery frames.
pub(super) fn resync_sse_frames<F>(
    initial: SseFrame,
    rx: broadcast::Receiver<SseFrame>,
    on_lag: F,
) -> impl Stream<Item = SseFrame>
where
    F: Fn(
            u64,
            &broadcast::Receiver<SseFrame>,
            &mut VecDeque<SseFrame>,
        ) -> Option<Option<broadcast::Receiver<SseFrame>>>
        + Send
        + 'static,
{
    let mut pending = VecDeque::with_capacity(2);
    pending.push_back(initial);
    stream::unfold((pending, rx, on_lag), |(mut pending, mut rx, on_lag)| async move {
        if let Some(frame) = pending.pop_front() {
            return Some((frame, (pending, rx, on_lag)));
        }
        match rx.recv().await {
            Ok(frame) => Some((frame, (pending, rx, on_lag))),
            Err(RecvError::Closed) => None,
            Err(RecvError::Lagged(dropped)) => {
                if let Some(new_rx) = on_lag(dropped, &rx, &mut pending)? {
                    rx = new_rx;
                }
                Some((pending.pop_front()?, (pending, rx, on_lag)))
            }
        }
    })
}

pub(super) type StatusResync =
    std::sync::Arc<dyn Fn() -> Option<(folo_api::StatusEvent, broadcast::Receiver<SseFrame>)> + Send + Sync>;

/// Streams `initial` then live frames from `rx`, emitting a lag warning and atomic status resync on lag.
pub(super) fn status_resync_sse_frames(
    initial: SseFrame,
    rx: broadcast::Receiver<SseFrame>,
    resync: Option<StatusResync>,
    log_frame: fn(folo_api::LogLine) -> SseFrame,
    status_frame: fn(folo_api::StatusEvent) -> SseFrame,
) -> impl Stream<Item = SseFrame> + Send {
    let lag_log = move |dropped: u64| {
        log_frame(folo_api::LogLine {
            t: crate::util::rfc3339(crate::util::unix_now()),
            level: folo_api::LogLevel::Warn,
            message: format!(
                "client fell behind; {dropped} events dropped (reload /metrics for the full history)"
            ),
        })
    };
    resync_sse_frames(initial, rx, move |dropped, rx, pending| {
        let Some(resync_fn) = resync.as_ref() else {
            pending.push_back(lag_log(dropped));
            return Some(None);
        };
        let (status, new_rx) = resync_fn()?;
        pending.push_back(lag_log(dropped.saturating_add(rx.len() as u64)));
        pending.push_back(status_frame(status));
        Some(Some(new_rx))
    })
}

/// Wraps a stream of [`SseFrame`]s in an axum [`Sse`] response that ends cleanly on server shutdown.
pub(super) fn sse_response<T: Stream<Item = SseFrame> + Send + 'static>(
    st: &AppState,
    frames: T,
) -> Sse<impl Stream<Item = std::result::Result<Event, Infallible>> + use<T>> {
    let mut shutdown = st.shutdown.subscribe();
    let stopped = async move {
        let _ = shutdown.wait_for(|v| *v).await;
    };
    Sse::new(frames.map(|f| Ok(f.to_sse())).take_until(stopped))
        .keep_alive(KeepAlive::new().interval(KEEP_ALIVE).text("keep-alive"))
}

async fn api_not_found(OriginalUri(uri): OriginalUri, method: Method) -> Error {
    Error::new(StatusCode::NOT_FOUND, "route_not_found", format!("no route for {method} {}", uri.path()))
        .hint("see docs/API.md for the endpoints")
}

async fn method_not_allowed(OriginalUri(uri): OriginalUri, method: Method) -> Error {
    Error::new(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        format!("{method} is not allowed on {}", uri.path()),
    )
}

#[derive(Deserialize)]
pub(super) struct ThumbParams {
    pub(super) thumb: Option<u32>,
}

#[derive(Deserialize)]
pub(super) struct LogsParams {
    pub(super) limit: Option<usize>,
    pub(super) after: Option<u64>,
}

#[cfg(test)]
pub(super) mod test_util {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
    use axum::response::Response;
    use futures_util::{Stream, StreamExt};
    use tokio::sync::{Notify, broadcast};

    use super::conditional_response;
    use crate::store::SseFrame;

    pub(crate) async fn body_bytes(r: Response) -> Vec<u8> {
        axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap().to_vec()
    }

    pub(crate) async fn verify_sse_lag_resync<S, B>(
        cap: usize,
        initial: SseFrame,
        stale: Vec<SseFrame>,
        fresh: SseFrame,
        build: B,
    ) -> Vec<SseFrame>
    where
        S: Stream<Item = SseFrame>,
        B: Fn(
            SseFrame,
            broadcast::Receiver<SseFrame>,
            Option<Arc<dyn Fn() -> Option<broadcast::Receiver<SseFrame>> + Send + Sync>>,
        ) -> S,
    {
        let (tx, rx1) = broadcast::channel::<SseFrame>(cap);
        let rx2 = tx.subscribe();
        for f in stale {
            let _ = tx.send(f);
        }
        let (resynced, ready) = (Arc::new(AtomicUsize::new(0)), Arc::new(Notify::new()));
        let tx_slot = Arc::new(std::sync::Mutex::new(Some(tx.clone())));
        let sub_fn: Arc<dyn Fn() -> Option<broadcast::Receiver<SseFrame>> + Send + Sync> = {
            let (tx_slot, resynced, ready) = (tx_slot.clone(), resynced.clone(), ready.clone());
            Arc::new(move || {
                let sub = tx_slot.lock().unwrap().as_ref()?.subscribe();
                if resynced.fetch_add(1, Ordering::SeqCst) + 1 == 2 {
                    ready.notify_one();
                }
                Some(sub)
            })
        };
        let post = tokio::spawn({
            let (tx_slot, ready) = (tx_slot.clone(), ready.clone());
            async move {
                ready.notified().await;
                if let Some(tx) = tx_slot.lock().unwrap().take() {
                    let _ = tx.send(fresh);
                }
            }
        });
        drop(tx);
        let (f1, f2): (Vec<SseFrame>, Vec<SseFrame>) = tokio::join!(
            build(initial.clone(), rx1, Some(sub_fn.clone())).collect(),
            build(initial.clone(), rx2, Some(sub_fn)).collect(),
        );
        post.await.unwrap();
        assert!(Arc::ptr_eq(&f1.last().unwrap().data, &f2.last().unwrap().data));

        let (tx_del, rx_del) = broadcast::channel::<SseFrame>(1);
        for _ in 0..2 {
            let _ = tx_del.send(SseFrame::new("stale", "{}"));
        }
        drop(tx_del);
        let del: Vec<SseFrame> = build(initial.clone(), rx_del, None).collect().await;
        assert_eq!(del.iter().map(|f| f.event).collect::<Vec<_>>(), [initial.event]);
        f1
    }

    /// Check that a lagged status stream resumes with the latest snapshot.
    pub(crate) async fn verify_status_sse_lag_resync<S, B>(
        status: impl Fn(folo_api::RunStatus) -> SseFrame,
        log: impl Fn(&str) -> SseFrame,
        steps: [SseFrame; 2],
        build: B,
    ) where
        S: Stream<Item = SseFrame>,
        B: Fn(SseFrame, broadcast::Receiver<SseFrame>, Option<crate::store::RunSseResync>) -> S,
    {
        use folo_api::{RunStatus, StatusEvent};
        let [s1, s2] = steps;
        let frames = verify_sse_lag_resync(
            4,
            status(RunStatus::Running),
            vec![s1, s2, status(RunStatus::Stopping), log("final"), status(RunStatus::Stopped)],
            log("post-resync"),
            |initial, rx, sub| {
                let resync: crate::store::RunSseResync =
                    Arc::new(move || Some((StatusEvent::new(RunStatus::Stopped, None), sub.as_ref()?()?)));
                build(initial, rx, Some(resync))
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["status", "log", "status", "log"]);
        assert!(frames[1].data.contains("5 events dropped"), "{}", frames[1].data);
        assert_eq!(serde_json::from_str::<StatusEvent>(&frames[2].data).unwrap().status, RunStatus::Stopped);
        assert!(frames[3].data.contains("post-resync"));
    }

    pub(crate) async fn assert_shared_sse(
        rxs: &mut [broadcast::Receiver<SseFrame>; 3],
        event: &str,
        needle: &str,
    ) {
        let (f0, f1, f2) =
            (rxs[0].recv().await.unwrap(), rxs[1].recv().await.unwrap(), rxs[2].recv().await.unwrap());
        assert!(f0.event == event && f0.data.contains(needle));
        assert!(Arc::ptr_eq(&f0.data, &f1.data) && Arc::ptr_eq(&f0.data, &f2.data));
    }

    pub(crate) async fn assert_closed(rxs: [broadcast::Receiver<SseFrame>; 3]) {
        for mut rx in rxs {
            assert!(matches!(rx.recv().await, Err(broadcast::error::RecvError::Closed)));
        }
    }

    #[tokio::test]
    async fn conditional_response_handles_strong_weak_if_none_match_and_if_match() {
        let hdrs = |pairs: &[(header::HeaderName, &str)]| {
            let mut h = HeaderMap::new();
            for (k, v) in pairs {
                h.insert(k, HeaderValue::from_str(v).unwrap());
            }
            h
        };
        for (etag, vary, cache, ct) in [
            ("\"abc\"", false, "no-cache", "image/jpeg"),
            ("W/\"abc\"", true, "no-cache", "application/json"),
        ] {
            let go = |hs: &[(header::HeaderName, &str)], cc: &'static str| {
                conditional_response(&hdrs(hs), etag, cc, vary, ct, b"hi".to_vec())
            };
            let res = go(&[], cache);
            assert_eq!(
                (
                    res.status(),
                    res.headers()[header::ETAG].to_str().unwrap(),
                    res.headers()[header::CONTENT_TYPE].to_str().unwrap()
                ),
                (StatusCode::OK, etag, ct)
            );
            assert!(res.headers().contains_key(header::VARY) == vary && body_bytes(res).await == b"hi");

            let alt = etag.strip_prefix("W/").map_or_else(|| format!("W/{etag}"), str::to_string);
            for inm in [etag.to_string(), alt, format!("\"other\", {etag}"), "*".into()] {
                let res = go(&[(header::IF_NONE_MATCH, &inm)], cache);
                assert_eq!(
                    (res.status(), res.headers()[header::CACHE_CONTROL].to_str().unwrap()),
                    (StatusCode::NOT_MODIFIED, cache),
                    "{inm}"
                );
                assert!(res.headers().contains_key(header::VARY) == vary && body_bytes(res).await.is_empty());
            }

            let imm = "public, max-age=31536000, immutable";
            let res = go(&[(header::IF_NONE_MATCH, "\"stale\"")], imm);
            assert_eq!(
                (res.status(), res.headers()[header::CACHE_CONTROL].to_str().unwrap()),
                (StatusCode::OK, imm)
            );

            let bad_im = if etag.starts_with("W/") { etag } else { "\"stale\"" };
            let res = go(&[(header::IF_MATCH, bad_im), (header::IF_NONE_MATCH, "*")], cache);
            assert_eq!(
                (res.status(), res.headers()[header::CACHE_CONTROL].to_str().unwrap()),
                (StatusCode::PRECONDITION_FAILED, "no-store")
            );
            assert!(body_bytes(res).await.is_empty());
            assert_eq!(go(&[(header::IF_MATCH, "*")], cache).status(), StatusCode::OK);
        }
    }
}
