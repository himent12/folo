//! `/healthz`, `/readyz` and `/metrics`, for orchestrators and monitoring. They live outside `/api`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Serialize;

use crate::error::Result;
use crate::{AppState, Token, metrics};

use super::{St, blocking, method_not_allowed, on_blocking_pool};

/// How long a readiness check waits for the store.
const CHECK_WAIT: Duration = Duration::from_secs(5);

/// The probes are open to everyone, as orchestrators call them without credentials. The metrics need the server's
/// token, if it has one.
pub(crate) fn routes(token: Option<Token>) -> Router<AppState> {
    let mut metrics = Router::new().route("/metrics", get(metrics));
    if let Some(token) = token {
        metrics = metrics.layer(axum::middleware::from_fn_with_state(token, crate::require_token));
    }
    Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .merge(metrics)
        .method_not_allowed_fallback(method_not_allowed)
        .layer(axum::middleware::map_response(no_store))
}

async fn no_store(mut res: Response) -> Response {
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    res
}

#[derive(Serialize)]
struct Liveness {
    status: &'static str,
}

/// Answers as long as the process serves requests at all, whatever state the store is in.
async fn healthz() -> Json<Liveness> {
    Json(Liveness { status: "ok" })
}

#[derive(Serialize)]
struct Ready {
    status: &'static str,
    checks: [Check; 2],
}

#[derive(Serialize)]
struct Check {
    name: &'static str,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<&'static str>,
}

impl Check {
    fn new(name: &'static str, outcome: Outcome) -> Check {
        Check { name, ok: outcome.is_ok(), message: outcome.err() }
    }
}

/// What a check found, with the message for the caller.
type Outcome = Result<(), &'static str>;

async fn readyz(State(st): St) -> impl IntoResponse {
    let store = st.store.clone();
    let store = st.readiness.check(move || store.ready()).await;
    // Read after the wait for the store, because the shutdown may begin meanwhile.
    let server = if *st.shutdown.borrow() { Err("the server is shutting down") } else { Ok(()) };
    let checks = [Check::new("server", server), Check::new("store", store)];
    let ready = checks.iter().all(|c| c.ok);
    let code = if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (code, Json(Ready { status: if ready { "ready" } else { "unavailable" }, checks }))
}

/// Checks the store for `/readyz`.
pub(crate) struct Readiness {
    /// Held by the check that runs, so a disk that hangs keeps one thread and not one per probe.
    checking: Arc<tokio::sync::Mutex<()>>,
    wait: Duration,
    failing: AtomicBool,
}

impl Default for Readiness {
    fn default() -> Readiness {
        Readiness { checking: Arc::default(), wait: CHECK_WAIT, failing: AtomicBool::new(false) }
    }
}

impl Readiness {
    /// The error is for everyone who can reach the server, so it names no paths. The log has the details, once per
    /// outage.
    async fn check(&self, look: impl FnOnce() -> Result<()> + Send + 'static) -> Outcome {
        let checking = self.checking.clone();
        let check = async move {
            let turn = checking.lock_owned().await;
            on_blocking_pool(move || {
                let _turn = turn;
                look()
            })
            .await
        };
        let (message, details) = match tokio::time::timeout(self.wait, check).await {
            Ok(Ok(Ok(()))) => {
                if self.failing.swap(false, Ordering::Relaxed) {
                    tracing::info!("ready again: the store can be read");
                }
                return Ok(());
            }
            Ok(Ok(Err(e))) => ("the store cannot be read; the server's log says why", e.to_string()),
            Ok(Err(e)) => ("the store cannot be checked; the server's log says why", e.to_string()),
            Err(_) => ("the store does not answer", format!("the store gave no answer in {:?}", self.wait)),
        };
        if !self.failing.swap(true, Ordering::Relaxed) {
            tracing::error!("not ready: {details}");
        }
        Err(message)
    }
}

async fn metrics(State(st): St) -> Result<impl IntoResponse> {
    let metrics = st.metrics.clone();
    let text = blocking(&st, move |s| Ok(metrics.render(&metrics::active_runs(s)))).await?;
    Ok(([(header::CONTENT_TYPE, metrics::CONTENT_TYPE)], text))
}

#[cfg(test)]
mod tests {
    use std::task::Poll;

    use tracing::Instrument;

    use super::*;

    #[tokio::test]
    async fn a_store_that_hangs_is_not_ready_and_holds_one_thread() {
        let mut readiness = Readiness { wait: Duration::from_millis(10), ..Readiness::default() };
        let (release, hung) = std::sync::mpsc::channel::<()>();
        let hangs = move || {
            let _ = hung.recv();
            Ok(())
        };
        assert_eq!(readiness.check(hangs).await, Err("the store does not answer"));

        let started = Arc::new(AtomicBool::new(false));
        let starts = started.clone();
        let second = move || {
            starts.store(true, Ordering::SeqCst);
            Ok(())
        };
        assert_eq!(readiness.check(second).await, Err("the store does not answer"));
        assert!(!started.load(Ordering::SeqCst), "a second check ran beside the one that hangs");

        drop(release);
        readiness.wait = Duration::from_secs(30);
        assert_eq!(readiness.check(|| Ok(())).await, Ok(()));
    }

    #[tokio::test]
    async fn what_the_store_logs_during_a_check_names_the_request() {
        let log = tracing::Dispatch::new(tracing_subscriber::registry());
        let _log = tracing::dispatcher::set_default(&log);
        let span = tracing::info_span!("request");
        let (tx, seen) = std::sync::mpsc::channel();
        let look = move || {
            tx.send(log.current_span().id().cloned()).unwrap();
            Ok(())
        };
        assert_eq!(Readiness::default().check(look).instrument(span.clone()).await, Ok(()));
        assert!(span.id().is_some() && seen.recv().unwrap() == span.id());
    }

    #[tokio::test]
    async fn a_shutdown_during_the_check_is_not_missed() {
        let st = AppState::new(Arc::new(crate::MockStore::new()));
        let turn = st.readiness.checking.clone().lock_owned().await;
        let mut probe = std::pin::pin!(readyz(State(st.clone())));
        assert!(std::future::poll_fn(|cx| Poll::Ready(probe.as_mut().poll(cx).is_pending())).await);
        st.shutdown.send_replace(true);
        drop(turn);
        assert_eq!(probe.await.into_response().status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn a_failed_check_says_nothing_about_the_machine() {
        let failed = || Err(crate::error::Error::io("reading /srv/private/folo: denied"));
        let message = Readiness::default().check(failed).await.unwrap_err();
        assert!(message.contains("cannot be read") && !message.contains("private"), "{message}");
    }
}
