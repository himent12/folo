//! Request counters and their Prometheus text exposition (`GET /metrics`, docs/API.md).
//!
//! [`observe`] counts every request by method, route template and status. The template keeps the number of series
//! small: ids, unknown paths and unknown methods never become labels. [`Metrics::render`] writes the counters as text,
//! together with the [`active_runs`] of the store.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{MatchedPath, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use folo_api::{RlRunStatus, RunStatus};

use crate::store::Store;
use crate::util::lock_m;

/// Content type of the Prometheus text format.
pub(crate) const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Status of a request whose caller left before there was an answer.
const CLIENT_LEFT: u16 = 499;

/// The `POST` routes that `folo_inference_requests_total` sums up, with their `endpoint` label.
const INFERENCE: [(&str, &str); 3] =
    [("/api/predict", "predict"), ("/api/models/{id}/profile", "profile"), ("/api/val", "val")];

/// The requests one server has answered since it was built.
pub(crate) struct Metrics {
    started: Instant,
    in_flight: AtomicU64,
    requests: Mutex<BTreeMap<Series, Requests>>,
}

/// The labels of a request.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Series {
    route: String,
    method: &'static str,
    status: u16,
}

#[derive(Clone, Copy, Default)]
struct Requests {
    count: u64,
    time: Duration,
}

/// Runs of one kind that wait and that work.
pub(crate) struct ActiveRuns {
    kind: &'static str,
    queued: usize,
    running: usize,
}

/// A request without an answer yet. It is counted when this is dropped, also when the handler panics or the caller
/// leaves.
struct InFlight {
    metrics: Arc<Metrics>,
    route: String,
    method: &'static str,
    started: Instant,
    status: Option<StatusCode>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let status = match self.status {
            Some(status) => status.as_u16(),
            None if std::thread::panicking() => StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
            None => CLIENT_LEFT,
        };
        self.metrics.in_flight.fetch_sub(1, Ordering::Relaxed);
        let series = Series { route: std::mem::take(&mut self.route), method: self.method, status };
        let mut requests = lock_m(&self.metrics.requests);
        let r = requests.entry(series).or_default();
        r.count += 1;
        r.time += self.started.elapsed();
    }
}

/// Counts the request, and times it up to the start of its answer.
pub(crate) async fn observe(State(metrics): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    metrics.in_flight.fetch_add(1, Ordering::Relaxed);
    let mut request = InFlight {
        metrics,
        route: route(&req),
        method: method(req.method()),
        started: Instant::now(),
        status: None,
    };
    let res = next.run(req).await;
    request.status = Some(res.status());
    res
}

/// The route template of a request. Requests that match none share `/api/*` or, for the web app's files, `/*`.
fn route(req: &Request) -> String {
    match req.extensions().get::<MatchedPath>() {
        Some(path) => path.as_str().to_string(),
        None if req.uri().path().starts_with("/api/") => "/api/*".into(),
        None => "/*".into(),
    }
}

fn method(method: &Method) -> &'static str {
    [
        (Method::GET, "GET"),
        (Method::HEAD, "HEAD"),
        (Method::POST, "POST"),
        (Method::PUT, "PUT"),
        (Method::DELETE, "DELETE"),
        (Method::OPTIONS, "OPTIONS"),
        (Method::PATCH, "PATCH"),
    ]
    .into_iter()
    .find_map(|(m, name)| (m == *method).then_some(name))
    .unwrap_or("OTHER")
}

/// The unfinished runs of every service `store` has.
pub(crate) fn active_runs(store: &dyn Store) -> Vec<ActiveRuns> {
    let run = |s: RunStatus| (s.is_active(), s == RunStatus::Queued);
    let rl_run = |s: RlRunStatus| (!s.is_terminal(), s == RlRunStatus::Queued);
    let benches = store.benches().ok().map(|b| b.active());
    let world = store.worlds().and_then(|w| w.list_runs()).ok();
    let rl = store.rl().and_then(|rl| rl.list_runs()).ok();
    let counts = [
        ("training", store.list_runs().ok().map(|runs| tally(runs.iter().map(|r| run(r.status))))),
        ("labeling", store.labeler().ok().map(|l| [0, l.running()])),
        ("benchmark", benches.map(|[queued, running, _]| [queued, running])),
        ("benchmark_loop", benches.map(|[_, _, loops]| [0, loops])),
        ("world", world.map(|runs| tally(runs.iter().map(|r| run(r.status))))),
        ("rl", rl.map(|runs| tally(runs.iter().map(|r| rl_run(r.status))))),
    ];
    // A service that this store does not have, or that cannot answer, has no series rather than a wrong zero.
    counts
        .into_iter()
        .filter_map(|(kind, n)| n.map(|[queued, running]| ActiveRuns { kind, queued, running }))
        .collect()
}

/// Turns `(active, queued)` states into how many wait and how many work.
fn tally(states: impl Iterator<Item = (bool, bool)>) -> [usize; 2] {
    states.filter(|(active, _)| *active).fold([0, 0], |[waiting, working], (_, queued)| {
        if queued { [waiting + 1, working] } else { [waiting, working + 1] }
    })
}

impl Default for Metrics {
    fn default() -> Metrics {
        Metrics { started: Instant::now(), in_flight: AtomicU64::new(0), requests: Mutex::default() }
    }
}

impl Metrics {
    /// The Prometheus text format (0.0.4) of everything counted so far. Series come in a fixed order.
    pub fn render(&self, active: &[ActiveRuns]) -> String {
        let requests = lock_m(&self.requests).clone();
        let mut out = Text(String::with_capacity(2048 + requests.len() * 256));

        out.family("folo_build_info", "gauge", "Version of the server; the value is always 1.");
        out.sample("folo_build_info", &[("version", env!("CARGO_PKG_VERSION"))], 1);
        out.family("folo_uptime_seconds", "gauge", "Seconds since the server started.");
        out.sample("folo_uptime_seconds", &[], self.started.elapsed().as_secs_f64());

        out.family(
            "folo_http_requests_in_flight",
            "gauge",
            "Requests whose answer has not started, this one included.",
        );
        out.sample("folo_http_requests_in_flight", &[], self.in_flight.load(Ordering::Relaxed));

        out.family("folo_http_requests_total", "counter", "Answered requests by method, route and status.");
        for (s, r) in &requests {
            let labels = [("method", s.method), ("route", &s.route), ("status", &s.status.to_string())];
            out.sample("folo_http_requests_total", &labels, r.count);
        }

        out.family(
            "folo_http_request_duration_seconds",
            "summary",
            "Time from a request to the start of its answer, by method and route.",
        );
        let mut by_route = BTreeMap::<_, Requests>::new();
        for (s, r) in &requests {
            let sum = by_route.entry((&s.route, s.method)).or_default();
            sum.count += r.count;
            sum.time += r.time;
        }
        for ((route, method), r) in by_route {
            let labels = [("method", method), ("route", route)];
            out.sample("folo_http_request_duration_seconds_sum", &labels, r.time.as_secs_f64());
            out.sample("folo_http_request_duration_seconds_count", &labels, r.count);
        }

        out.family(
            "folo_inference_requests_total",
            "counter",
            "Answered inference requests by endpoint and outcome.",
        );
        for (route, endpoint) in INFERENCE {
            let answered = |ok: bool| -> u64 {
                let of = |s: &Series| s.method == "POST" && s.route == route && (s.status < 400) == ok;
                requests.iter().filter(|(s, _)| of(s)).map(|(_, r)| r.count).sum()
            };
            for (outcome, n) in [("ok", answered(true)), ("error", answered(false))] {
                let labels = [("endpoint", endpoint), ("outcome", outcome)];
                out.sample("folo_inference_requests_total", &labels, n);
            }
        }

        out.family("folo_active_runs", "gauge", "Unfinished runs by kind and state.");
        for runs in active {
            for (state, n) in [("queued", runs.queued), ("running", runs.running)] {
                out.sample("folo_active_runs", &[("kind", runs.kind), ("state", state)], n);
            }
        }
        out.0
    }
}

/// The exposition being written.
struct Text(String);

impl Text {
    fn family(&mut self, name: &str, kind: &str, help: &str) {
        let _ = writeln!(self.0, "# HELP {name} {help}\n# TYPE {name} {kind}");
    }

    /// Label values are written as they are: all of them are fixed texts of this crate without `\\`, `"` or newlines.
    fn sample(&mut self, name: &str, labels: &[(&str, &str)], value: impl std::fmt::Display) {
        self.0.push_str(name);
        for (i, (label, v)) in labels.iter().enumerate() {
            let _ = write!(self.0, "{}{label}=\"{v}\"", if i == 0 { '{' } else { ',' });
        }
        let _ = writeln!(self.0, "{} {value}", if labels.is_empty() { "" } else { "}" });
    }
}
