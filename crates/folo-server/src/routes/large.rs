//! Large JSON answers: gzip runs on the blocking pool, like the work that made them.
//!
//! [`CompressionLayer`](tower_http::compression::CompressionLayer) compresses while the body is sent, so on an async
//! worker. For the whole history of a long run that takes 100 ms or more, during which the worker answers nobody else.

use std::convert::Infallible;
use std::future::ready;
use std::sync::Arc;

use axum::Json;
use axum::body::{Body, HttpBody};
use axum::extract::{Request, State};
use axum::http::{Method, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::stream;
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::error::Error;

/// JSON from this size on is compressed on the blocking pool; less takes well under a millisecond where it is.
const LARGE_BYTES: u64 = 64 * 1024;

/// Marks an answer whose whole body is large and already in memory.
#[derive(Clone, Copy)]
struct Large;

/// `value` as a JSON answer. Serializing (and dropping) a long history takes a while: call this on the blocking pool.
pub(super) fn json_answer<T: Serialize>(value: T) -> Response {
    mark(Json(value).into_response())
}

/// Has the body of `res` compressed on the blocking pool if it is large. Only for bodies that are already in memory: one
/// that is still being read would hold a blocking thread until it ends.
pub(super) fn mark(mut res: Response) -> Response {
    if res.body().size_hint().exact().is_some_and(|n| n >= LARGE_BYTES) {
        res.extensions_mut().insert(Large);
    }
    res
}

/// How many answers are compressed at once: one per CPU thread.
pub(crate) fn compress_slots() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(std::thread::available_parallelism().map_or(4, usize::from)))
}

/// Finishes the compression of large answers before they are sent. Goes around the compression layer, which decides
/// whether and how to compress.
pub(crate) async fn compress_large(
    State(slots): State<Arc<Semaphore>>,
    req: Request,
    next: Next,
) -> Response {
    let head = req.method() == Method::HEAD;
    let mut res = next.run(req).await;
    let large = res.extensions_mut().remove::<Large>().is_some();
    if !large || head || !res.headers().contains_key(header::CONTENT_ENCODING) {
        return res;
    }
    let slot = slots.acquire_owned().await.expect("the semaphore is never closed");
    let (parts, body) = res.into_parts();
    let handle = tokio::runtime::Handle::current();
    let compressed = tokio::task::spawn_blocking(move || {
        // Held by the work itself, which goes on when the client hangs up.
        let _slot = slot;
        handle.block_on(axum::body::to_bytes(body, usize::MAX))
    });
    match compressed.await {
        // A stream has no length to announce, so the headers stay those of the compression layer.
        Ok(Ok(bytes)) => {
            Response::from_parts(parts, Body::from_stream(stream::once(ready(Ok::<_, Infallible>(bytes)))))
        }
        Ok(Err(e)) => Error::internal(format!("compressing the answer: {e}")).into_response(),
        Err(e) => Error::internal(format!("task failed: {e}")).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use axum::Router;
    use axum::middleware::from_fn_with_state;
    use axum::routing::get;
    use futures_util::StreamExt;
    use tower::ServiceExt;
    use tower_http::compression::CompressionLayer;

    use super::*;

    /// The answers must be those of the compression layer alone, byte for byte. Only large ones come in one piece.
    #[tokio::test]
    async fn large_answers_equal_those_of_the_compression_layer() {
        let numbers = |n: u64| move || async move { json_answer((0..n).collect::<Vec<_>>()) };
        let plain = Router::new()
            .route("/small", get(numbers(1000)))
            .route("/large", get(numbers(100_000)))
            .layer(CompressionLayer::new());
        let ours = plain.clone().layer(from_fn_with_state(compress_slots(), compress_large));
        for (path, method, accept, in_one_piece) in [
            ("/large", Method::GET, "gzip", true),
            ("/large", Method::GET, "br, gzip;q=0.5", true),
            ("/large", Method::GET, "gzip;q=0", false),
            ("/large", Method::GET, "identity", false),
            ("/large", Method::HEAD, "gzip", false),
            ("/small", Method::GET, "gzip", false),
        ] {
            let send = async |app: &Router| {
                let req =
                    Request::builder().uri(path).method(&method).header(header::ACCEPT_ENCODING, accept);
                let res = app.clone().oneshot(req.body(Body::empty()).unwrap()).await.unwrap();
                let (status, headers) = (res.status(), res.headers().clone());
                let pieces: Vec<_> =
                    res.into_body().into_data_stream().map(|piece| piece.unwrap()).collect().await;
                (status, headers, pieces)
            };
            let (want, got) = (send(&plain).await, send(&ours).await);
            let case = format!("{method} {path} {accept}");
            assert_eq!((&got.0, &got.1), (&want.0, &want.1), "{case}");
            assert!(got.2.concat() == want.2.concat(), "{case}");
            assert_eq!(got.2.len() == 1 && want.2.len() > 1, in_one_piece, "{case}");
        }
    }
}
