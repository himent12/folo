//! HTTP handlers for every endpoint of `docs/API.md`.
//!
//! [`api`] is the `/api` router: every path and the handler it calls. A handler parses the request, calls the
//! [`Store`] (through [`blocking`] when the call may read files or burn CPU) and turns the answer into JSON, SSE or
//! bytes; errors leave as [`Error`]. One file per area, named for the `docs/API.md` section it serves:
//! - `system`: *System* (`/health`, `/system`) and *Throughput and estimates* (`/system/throughput`,
//!   `/system/benchmark`);
//! - `datasets`: *Datasets*; `models`: *Models* (`/models`) and *Validation* (`/val`); `inference`: *Inference*;
//! - `runs`: *Training runs* (also `/runs/estimate` of *Throughput and estimates*), with the SSE stream of a run;
//! - `uploads`: *Uploads*; `cloud`: *Cloud compute*; `label`: *Agent labeling*;
//! - `bench`: *Vision benchmarks* (its own [`Router`], merged into [`api`]).

macro_rules! handler {
    (sync |$s:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St| async move {
            let $s: &dyn crate::store::Store = &*st.store;
            let v: crate::error::Result<_> = $b;
            Ok::<_, crate::error::Error>(axum::Json(v?))
        }
    };
    (sync |$s:ident, $id:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1| async move {
            let ($s, $id): (&dyn crate::store::Store, &str) = (&*st.store, &$id);
            let v: crate::error::Result<_> = $b;
            Ok::<_, crate::error::Error>(axum::Json(v?))
        }
    };
    (sync |$s:ident, $a:ident, $c:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath(($a, $c)): crate::routes::Path2| async move {
            let ($s, $a, $c): (&dyn crate::store::Store, &str, &str) = (&*st.store, &$a, &$c);
            let v: crate::error::Result<_> = $b;
            Ok::<_, crate::error::Error>(axum::Json(v?))
        }
    };
    ($k:ident |$s:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St| async move { crate::routes::$k(&st, move |$s| $b).await }
    };
    ($k:ident |$s:ident, $id:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath($id): crate::routes::Path1| async move {
            crate::routes::$k(&st, move |$s| { let $id: &str = &$id; $b }).await
        }
    };
    ($k:ident |$s:ident, $a:ident, $c:ident| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiPath(($a, $c)): crate::routes::Path2| async move {
            crate::routes::$k(&st, move |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b }).await
        }
    };
    ($k:ident |$s:ident, $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St, crate::error::ApiJson($r): crate::error::ApiJson<$t>| async move {
            crate::routes::$k(&st, move |$s| $b).await
        }
    };
    ($k:ident |$s:ident, $id:ident, $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St,
         crate::error::ApiPath($id): crate::routes::Path1,
         crate::error::ApiJson($r): crate::error::ApiJson<$t>| async move {
            crate::routes::$k(&st, move |$s| { let $id: &str = &$id; $b }).await
        }
    };
    ($k:ident |$s:ident, $a:ident, $c:ident, $r:ident: $t:ty| $b:expr) => {
        |axum::extract::State(st): crate::routes::St,
         crate::error::ApiPath(($a, $c)): crate::routes::Path2,
         crate::error::ApiJson($r): crate::error::ApiJson<$t>| async move {
            crate::routes::$k(&st, move |$s| { let ($a, $c): (&str, &str) = (&$a, &$c); $b }).await
        }
    };
}

mod bench;
mod cloud;
mod datasets;
mod inference;
mod label;
mod models;
mod runs;
pub(crate) mod system;
mod uploads;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, OriginalUri, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{Stream, StreamExt, stream};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::{self, error::RecvError};

use crate::AppState;
use crate::error::{ApiPath, Error, Result};
use crate::store::{SseFrame, Store};

pub(crate) use datasets::serve_image;

pub(super) type St = State<AppState>;
pub(super) type Path1 = ApiPath<String>;
pub(super) type Path2 = ApiPath<(String, String)>;

/// Largest accepted request body for uploads (`POST /api/predict`, images of a labeling job).
pub const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;
/// Default and maximum page size of `GET /api/datasets/{id}/images`.
pub const DEFAULT_LIMIT: u64 = 100;
/// Maximum page size of `GET /api/datasets/{id}/images`.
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
        .route("/predict", post(inference::predict).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)))
        .route("/predict/stream", get(inference::predict_stream))
        .merge(datasets::routes())
        .merge(models::routes())
        .merge(runs::routes())
        .merge(uploads::routes())
        .merge(cloud::routes())
        .merge(label::routes())
        .merge(bench::routes())
        .fallback(api_not_found)
        .method_not_allowed_fallback(method_not_allowed)
}

/// Runs a store call on the blocking pool (stores may read files or burn CPU).
pub(crate) async fn blocking<T: Send + 'static>(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<T> + Send + 'static,
) -> Result<T> {
    let store = st.store.clone();
    tokio::task::spawn_blocking(move || f(&*store))
        .await
        .map_err(|e| Error::internal(format!("task failed: {e}")))?
}

pub(super) async fn json<T: Send + 'static>(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<T> + Send + 'static,
) -> Result<Json<T>> {
    Ok(Json(blocking(st, f).await?))
}

pub(super) async fn created<T: Serialize + Send + 'static>(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<T> + Send + 'static,
) -> Result<Response> {
    Ok((StatusCode::CREATED, Json(blocking(st, f).await?)).into_response())
}

pub(super) async fn no_content(
    st: &AppState,
    f: impl FnOnce(&dyn Store) -> Result<()> + Send + 'static,
) -> Result<StatusCode> {
    blocking(st, f).await?;
    Ok(StatusCode::NO_CONTENT)
}

pub(super) fn bad_query(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_query", msg)
}

pub(super) fn invalid_body(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg)
}

pub(super) fn deserialize_err(e: impl std::fmt::Display) -> Error {
    Error::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        "invalid_body",
        format!("Failed to deserialize the JSON body into the target type: {e}"),
    )
}

pub(super) fn page_limit(limit: Option<u64>) -> u64 {
    limit.unwrap_or(DEFAULT_LIMIT).min(MAX_LIMIT)
}

pub(super) fn clamp_thumb(thumb: Option<u32>) -> Option<u32> {
    thumb.map(|t| t.clamp(16, 2048))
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
    let etag_val = HeaderValue::from_str(etag).expect("ASCII ETag");
    let cc = HeaderValue::from_static(cache);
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

/// Wraps a stream of [`SseFrame`]s in an axum [`Sse`] response that ends cleanly on server shutdown.
pub(super) fn sse_response<T: Stream<Item = SseFrame> + Send + 'static>(
    st: &AppState,
    frames: T,
) -> Sse<impl Stream<Item = std::result::Result<Event, Infallible>> + use<T>> {
    let mut shutdown = st.shutdown.subscribe();
    let stopped = async move {
        let _ = shutdown.wait_for(|v| *v).await;
    };
    let events = frames.map(|f| Ok(f.to_sse())).take_until(stopped);
    Sse::new(events).keep_alive(KeepAlive::new().interval(KEEP_ALIVE).text("keep-alive"))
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
struct ThumbParams {
    thumb: Option<u32>,
}

#[derive(Deserialize)]
struct LogsParams {
    limit: Option<usize>,
    after: Option<u64>,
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
        let _ = tx_del.send(SseFrame::new("stale", "{}"));
        let _ = tx_del.send(SseFrame::new("stale", "{}"));
        drop(tx_del);
        let del: Vec<SseFrame> = build(initial.clone(), rx_del, None).collect().await;
        assert_eq!(del.iter().map(|f| f.event).collect::<Vec<_>>(), [initial.event]);
        f1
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
        for (etag, vary, cache, ct) in [
            ("\"abc\"", false, "no-cache", "image/jpeg"),
            ("W/\"abc\"", true, "no-cache", "application/json"),
        ] {
            let res = conditional_response(&HeaderMap::new(), etag, cache, vary, ct, b"hi".to_vec());
            assert_eq!(
                (res.status(), &res.headers()[header::ETAG], &res.headers()[header::CONTENT_TYPE]),
                (StatusCode::OK, &HeaderValue::from_str(etag).unwrap(), &HeaderValue::from_static(ct))
            );
            assert_eq!(res.headers().contains_key(header::VARY), vary);
            assert_eq!(body_bytes(res).await, b"hi");

            let alt = etag.strip_prefix("W/").map_or_else(|| format!("W/{etag}"), str::to_string);
            for inm in [etag.to_string(), alt, format!("\"other\", {etag}"), "*".into()] {
                let mut h = HeaderMap::new();
                h.insert(header::IF_NONE_MATCH, HeaderValue::from_str(&inm).unwrap());
                let res = conditional_response(&h, etag, cache, vary, ct, b"hi".to_vec());
                assert_eq!(
                    (res.status(), res.headers()[header::CACHE_CONTROL].to_str().unwrap()),
                    (StatusCode::NOT_MODIFIED, cache),
                    "{inm}"
                );
                assert_eq!(res.headers().contains_key(header::VARY), vary);
                assert!(body_bytes(res).await.is_empty());
            }

            let mut stale = HeaderMap::new();
            stale.insert(header::IF_NONE_MATCH, HeaderValue::from_static("\"stale\""));
            let res = conditional_response(
                &stale,
                etag,
                "public, max-age=31536000, immutable",
                vary,
                ct,
                b"hi".to_vec(),
            );
            assert_eq!(
                (res.status(), res.headers()[header::CACHE_CONTROL].to_str().unwrap()),
                (StatusCode::OK, "public, max-age=31536000, immutable")
            );

            // If-Match failure takes precedence over If-None-Match (RFC 9110 §13.2.2), and 412 is never cached.
            let mut im = HeaderMap::new();
            im.insert(
                header::IF_MATCH,
                HeaderValue::from_static(if etag.starts_with("W/") { etag } else { "\"stale\"" }),
            );
            im.insert(header::IF_NONE_MATCH, HeaderValue::from_static("*"));
            let res = conditional_response(&im, etag, cache, vary, ct, b"hi".to_vec());
            assert_eq!(
                (res.status(), res.headers()[header::CACHE_CONTROL].to_str().unwrap()),
                (StatusCode::PRECONDITION_FAILED, "no-store")
            );
            assert!(body_bytes(res).await.is_empty());

            let mut im_star = HeaderMap::new();
            im_star.insert(header::IF_MATCH, HeaderValue::from_static("*"));
            assert_eq!(
                conditional_response(&im_star, etag, cache, vary, ct, b"hi".to_vec()).status(),
                StatusCode::OK
            );
        }
    }
}
