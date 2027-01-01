//! FOLO Studio HTTP + SSE server (`docs/API.md`), built on axum around [`Store`].

pub mod bench;
pub mod cli;
pub mod cloud;
mod engine;
pub mod error;
mod index;
pub mod label;
mod metrics;
pub mod mock;
mod models;
mod probe;
mod raster;
pub mod real;
mod request_id;
pub mod rl;
mod routes;
mod runs;
mod stats;
pub mod store;
mod swarm;
#[doc(hidden)]
pub use swarm::Worker as SwarmWorker;
pub mod system;
mod tasks;
pub mod throughput;
pub mod tls;
mod uploads;
mod util;
pub mod web;
pub mod world;

use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::serve::{Listener, ListenerExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tower_http::CompressionLevel;
use tower_http::compression::CompressionLayer;
use tower_http::compression::predicate::{DefaultPredicate, NotForContentType, Predicate};
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};
use tower_http::trace::{DefaultOnResponse, TraceLayer};
use tracing::Level;

pub use folo_api as api;
pub use index::{
    Fingerprint, coco_dangling_annotation_links, dangling_link_message, data_error, enrich_dangling_symlinks,
};
pub use mock::MockStore;
pub use real::RealStore;
pub use runs::STOP_REQUESTED;
pub use store::Store;
pub use tls::{TlsConfig, TlsError, TlsErrorKind};

/// Level of the gzip answers. Compressing this API's JSON takes about a third of the time of the default (6), for 4-5%
/// more bytes, so it is ahead on any link faster than a few Mbit/s; level 1 is faster still but 48-64% larger.
const GZIP_LEVEL: CompressionLevel = CompressionLevel::Precise(4);

/// Which browser origins may call the API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cors {
    /// Any `http(s)://localhost:*`, `127.0.0.1:*` or `[::1]:*` origin.
    #[default]
    Loopback,
    /// Any origin (fully permissive).
    Any,
}

/// Where FOLO Studio's static files come from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum WebSource {
    /// No web app: only the API.
    #[default]
    None,
    /// A built web app on disk (`apps/studio/dist`), used when it holds `index.html`.
    Dir(PathBuf),
    /// The web app compiled into the binary (`embed-web` feature).
    Embedded,
}

/// Bearer token required on `/api` requests when configured; hidden in `Debug` and compared in constant time.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl Token {
    /// Wraps `secret`, returning `None` if empty.
    pub fn new(secret: impl Into<String>) -> Option<Token> {
        let secret = secret.into();
        (!secret.is_empty()).then_some(Token(secret))
    }

    fn matches(&self, presented: &[u8]) -> bool {
        let token = self.0.as_bytes();
        let diff = token.iter().enumerate().fold(token.len() ^ presented.len(), |d, (i, &t)| {
            d | usize::from(t ^ presented.get(i).copied().unwrap_or(0))
        });
        std::hint::black_box(diff) == 0
    }
}

impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(…)")
    }
}

/// Server options.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The web app to serve outside `/api`.
    pub web: WebSource,
    /// CORS policy.
    pub cors: Cors,
    /// Bearer token required for `/api` requests (`None`: open on loopback).
    pub token: Option<Token>,
    /// Bind address; loopback or `None` enables the DNS-rebinding `Host` guard.
    pub bind: Option<IpAddr>,
    /// Extra `Host` names permitted by the loopback `Host` guard.
    pub allow_hosts: Vec<String>,
}

/// Shared handler state.
#[derive(Clone)]
pub struct AppState {
    store: Arc<dyn Store>,
    probe: Arc<system::SystemProbe>,
    system_ready: Arc<routes::system::Preparation>,
    readiness: Arc<routes::ops::Readiness>,
    metrics: Arc<metrics::Metrics>,
    shutdown: Arc<watch::Sender<bool>>,
    web_wasm: bool,
    swarm_worker: bool,
}

impl AppState {
    /// The state of a server without a web app or swarm worker.
    fn new(store: Arc<dyn Store>) -> AppState {
        AppState {
            store,
            probe: Arc::default(),
            system_ready: Arc::default(),
            readiness: Arc::default(),
            metrics: Arc::default(),
            shutdown: Arc::new(watch::channel(false).0),
            web_wasm: false,
            swarm_worker: false,
        }
    }
}

/// Configured HTTP server with router and SSE shutdown channel.
pub struct Server {
    router: Router,
    shutdown: Arc<watch::Sender<bool>>,
    store: Arc<dyn Store>,
    token: bool,
}

crate::util::delegate_methods! {
    /// True when `dir` holds an `index.html`.
    pub fn web_dir_ready(dir: &Path) -> bool => dir.join("index.html").is_file();
    fn request_span(req: &Request) -> tracing::Span => tracing::info_span!("request", method = %req.method(), uri = req.uri().path(), version = ?req.version(), request_id = req.headers().get(request_id::HEADER).and_then(|id| id.to_str().ok()));
}

fn is_loopback_origin(origin: &HeaderValue) -> bool {
    let Ok(o) = origin.to_str() else { return false };
    let Some(rest) = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")) else { return false };
    let host = if rest.starts_with('[') {
        rest.split(']').next().map_or("", |h| &h[1..])
    } else {
        rest.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn is_same_origin(origin: &HeaderValue, host: Option<&HeaderValue>) -> bool {
    let (Ok(o), Some(Ok(h))) = (origin.to_str(), host.map(HeaderValue::to_str)) else { return false };
    let authority = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")).unwrap_or("");
    !authority.is_empty() && authority.eq_ignore_ascii_case(h)
}

fn host_name(host: &str) -> Option<String> {
    let (name, port) = if host.starts_with('[') {
        let end = host.find(']')? + 1;
        let rest = &host[end..];
        (&host[..end], if rest.is_empty() { None } else { Some(rest.strip_prefix(':')?) })
    } else {
        host.split_once(':').map_or((host, None), |(n, p)| (n, Some(p)))
    };
    if name.is_empty() || port.is_some_and(|p| p.parse::<u16>().is_err()) {
        return None;
    }
    Some(name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase())
}

fn is_loopback_name(name: &str) -> bool {
    name == "localhost"
        || name.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
        || name
            .strip_prefix('[')
            .and_then(|n| n.strip_suffix(']'))
            .and_then(|n| n.parse::<Ipv6Addr>().ok())
            .is_some_and(|ip| ip.is_loopback())
}

async fn guard_host(State(allowed): State<Arc<[String]>>, req: Request, next: Next) -> Response {
    let host = match req.headers().get(header::HOST) {
        Some(h) => Some(h.to_str().unwrap_or("")),
        None => req.uri().authority().map(|a| a.as_str()),
    };
    let Some(host) = host else { return next.run(req).await };
    if host_name(host).is_some_and(|n| is_loopback_name(&n) || allowed.contains(&n)) {
        return next.run(req).await;
    }
    error::Error::new(
        StatusCode::FORBIDDEN,
        "forbidden_host",
        format!("this server listens on loopback and does not answer requests for host '{host}'"),
    )
    .hint(
        "reach it as localhost or 127.0.0.1; for a tunnel or reverse proxy that keeps its own Host, start the \
         server with --allow-host <name> (and --token when others can reach that name)",
    )
    .into_response()
}

async fn log_request(req: Request, next: Next) -> Response {
    let (method, uri, t0) = (req.method().clone(), req.uri().path().to_owned(), std::time::Instant::now());
    let res = next.run(req).await;
    let (status, ms) = (res.status().as_u16(), t0.elapsed().as_secs_f64() * 1e3);
    if matches!(method, Method::GET | Method::HEAD | Method::OPTIONS)
        && !res.status().is_client_error()
        && !res.status().is_server_error()
    {
        tracing::debug!(%method, uri, status, ms, "request");
    } else {
        tracing::info!(%method, uri, status, ms, "request");
    }
    res
}

async fn require_token(State(token): State<Token>, req: Request, next: Next) -> Response {
    let open = matches!(req.method(), &Method::OPTIONS)
        || (matches!(req.method(), &Method::GET | &Method::HEAD) && req.uri().path() == "/health");
    let presented = req.headers().get(header::AUTHORIZATION).map(|v| {
        let v = v.as_bytes();
        match v.get(..7) {
            Some(scheme) if scheme.eq_ignore_ascii_case(b"bearer ") => &v[7..],
            _ => &[][..],
        }
    });
    if open || presented.is_some_and(|p| token.matches(p)) {
        return next.run(req).await;
    }
    let message = match presented {
        None => "this server needs a token: send `Authorization: Bearer <token>`",
        Some(_) => "the token is not this server's",
    };
    let mut res = error::Error::new(StatusCode::UNAUTHORIZED, "unauthorized", message)
        .hint(
            "send the token the server was started with (`folo serve --token` or FOLO_TOKEN) as \
             `Authorization: Bearer <token>`",
        )
        .into_response();
    res.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    res
}

async fn guard_origin(State(cors): State<Cors>, req: Request, next: Next) -> Response {
    if cors == Cors::Loopback
        && !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS)
        && let Some(origin) = req.headers().get(header::ORIGIN)
        && !is_loopback_origin(origin)
        && !is_same_origin(origin, req.headers().get(header::HOST))
    {
        let o = origin.to_str().unwrap_or("?");
        return error::Error::new(
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            format!("requests from origin '{o}' are not allowed"),
        )
        .hint("only localhost pages may change state; start the server with --cors-any to allow every origin")
        .into_response();
    }
    next.run(req).await
}

async fn web_dir_cache(State(dir): State<Arc<PathBuf>>, mut req: Request, next: Next) -> Response {
    req.headers_mut().remove(header::IF_MODIFIED_SINCE);
    let path = req.uri().path().trim_start_matches('/').to_string();
    let plain = path.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b))
        && path.split('/').all(|s| !s.is_empty() && s != ".." && !s.ends_with('.'));
    let mut res = next.run(req).await;
    if matches!(res.status(), StatusCode::OK | StatusCode::PARTIAL_CONTENT)
        && !res.headers().contains_key(header::CACHE_CONTROL)
    {
        let cache = if plain && web::hashed_name(&path) && web::dir_is_vite_build(&dir).await {
            web::cache_control(&path)
        } else {
            "no-cache"
        };
        res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    }
    res
}

async fn no_cache(mut res: Response) -> Response {
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

async fn web_not_built() -> impl IntoResponse {
    (
        StatusCode::NOT_FOUND,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        "FOLO Studio is not built. Run `npm ci && npm run build` in apps/studio/ (or pass --web-dir, or build folo with \
         --features embed-web), or use the Vite dev server on :5173. The API is under /api.\n",
    )
}

impl Server {
    crate::util::delegate_methods! {
        /// Builds the router around `store`.
        pub fn new(store: Arc<dyn Store>, opts: Options) -> Server => { let embedded = (opts.web == WebSource::Embedded).then(web::embedded).flatten(); Server::with_embedded(store, opts, embedded) };
        /// Cheaply clones the underlying axum router.
        pub fn router(&self) -> Router => self.router.clone();
        /// Ends every open SSE stream.
        pub fn close_streams(&self) => { self.shutdown.send_replace(true); };
    }

    fn with_embedded(
        store: Arc<dyn Store>,
        opts: Options,
        embedded: Option<&'static [web::EmbeddedFile]>,
    ) -> Server {
        let web_wasm = match (&opts.web, embedded) {
            (WebSource::Dir(dir), _) if web_dir_ready(dir) => web::dir_has_folo_wasm(dir),
            (_, Some(files)) => web::has_folo_wasm(files),
            _ => false,
        };
        let state = AppState {
            web_wasm,
            swarm_worker: opts.token.is_some() && store.swarm_worker().is_some(),
            ..AppState::new(store.clone())
        };
        let (shutdown, metrics) = (state.shutdown.clone(), state.metrics.clone());
        let token = opts.token.is_some();
        let check_host = opts.bind.is_none_or(|ip| ip.to_canonical().is_loopback());
        let allow_hosts: Arc<[String]> =
            opts.allow_hosts.iter().filter_map(|h| host_name(h.trim())).collect();
        let mut api = routes::api();
        if state.swarm_worker {
            api = api.merge(swarm::routes());
        }
        if let Some(t) = &opts.token {
            api = api.layer(axum::middleware::from_fn_with_state(t.clone(), require_token));
        }
        let mut router =
            Router::new().nest("/api", api).merge(routes::ops::routes(opts.token)).with_state(state);
        router = match (opts.web, embedded) {
            (WebSource::Dir(dir), _) if web_dir_ready(&dir) => {
                let shell = axum::routing::any_service(ServeFile::new(dir.join("index.html")))
                    .layer(axum::middleware::map_response(no_cache));
                let spa = ServeDir::new(&dir).fallback(shell);
                let cached = axum::middleware::from_fn_with_state(Arc::new(dir), web_dir_cache);
                router.fallback_service(Router::new().fallback_service(spa).layer(cached))
            }
            (_, Some(files)) => {
                router.fallback(move |method: Method, uri: Uri, headers: HeaderMap| async move {
                    web::respond(files, &method, &uri, &headers)
                })
            }
            _ => router.fallback(web_not_built),
        };
        let cors = match opts.cors {
            Cors::Any => CorsLayer::permissive(),
            Cors::Loopback => CorsLayer::new()
                .allow_origin(AllowOrigin::predicate(|o, _| is_loopback_origin(o)))
                .allow_methods([
                    Method::GET,
                    Method::HEAD,
                    Method::POST,
                    Method::PUT,
                    Method::DELETE,
                    Method::OPTIONS,
                ])
                .allow_headers(tower_http::cors::Any)
                .expose_headers([header::ETAG, header::CONTENT_DISPOSITION, request_id::HEADER]),
        };
        let mut router = router
            .layer(axum::middleware::from_fn_with_state(opts.cors, guard_origin))
            .layer(CompressionLayer::new().quality(GZIP_LEVEL).compress_when(
                DefaultPredicate::new().and(NotForContentType::const_new("application/octet-stream")),
            ))
            .layer(axum::middleware::from_fn_with_state(routes::compress_slots(), routes::compress_large))
            .layer(cors);
        if check_host {
            router = router.layer(axum::middleware::from_fn_with_state(allow_hosts, guard_host));
        }
        let router = router
            .layer(axum::middleware::from_fn_with_state(metrics, metrics::observe))
            .layer(axum::middleware::from_fn(log_request))
            .layer(
                TraceLayer::new_for_http()
                    .make_span_with(request_span)
                    .on_response(DefaultOnResponse::new().level(Level::DEBUG)),
            )
            .layer(axum::middleware::from_fn(request_id::assign));
        Server { router, shutdown, store, token }
    }

    /// Serves over HTTP until `signal` resolves, then drains connections and shuts down the store.
    pub async fn serve(
        self,
        listener: TcpListener,
        signal: impl Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        self.warn_unprotected_listener(&listener);
        let shutdown = self.shutdown.clone();
        let served = axum::serve(no_delay(listener), self.router)
            .with_graceful_shutdown(async move {
                signal.await;
                tracing::info!("shutting down");
                shutdown.send_replace(true);
            })
            .await;
        finish_shutdown(self.store, served).await
    }

    /// Serves over HTTPS using `tls` until `signal` resolves, then drains connections and shuts down the store.
    pub async fn serve_tls(
        self,
        listener: TcpListener,
        tls: TlsConfig,
        signal: impl Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        self.warn_unprotected_listener(&listener);
        let served = tls::serve_tls(listener, self.router, tls, self.shutdown, signal).await;
        finish_shutdown(self.store, served).await
    }

    fn warn_unprotected_listener(&self, listener: &TcpListener) {
        if !self.token
            && let Ok(addr) = listener.local_addr()
            && !addr.ip().is_loopback()
        {
            tracing::warn!(
                %addr,
                "the API has no token and listens beyond loopback: anyone who can reach this port can use it \
                 (start the server with --token)"
            );
        }
    }
}

async fn finish_shutdown(store: Arc<dyn Store>, served: std::io::Result<()>) -> std::io::Result<()> {
    let _ = tokio::task::spawn_blocking(move || store.shutdown()).await;
    served
}

/// Resolves on Ctrl+C (and SIGTERM on Unix).
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            s.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
}

/// Sends small writes at once, as the HTTPS listener does. Otherwise a live event that is written just after another one
/// waits until the client has acknowledged that one, a full round trip, and an answer on another connection can
/// overtake it.
fn no_delay(listener: TcpListener) -> impl Listener<Io = TcpStream, Addr = SocketAddr> {
    listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    static WEB: &[web::EmbeddedFile] = &[web::EmbeddedFile {
        path: "index.html",
        bytes: b"<!doctype html><html><head><title>FOLO Studio</title></head><body><div id=app></div></body></html>",
        etag: "W/\"i1\"",
    }];

    async fn web_request(method: Method, headers: &[(header::HeaderName, &str)]) -> Response {
        let server = Server::with_embedded(Arc::new(MockStore::new()), Options::default(), Some(WEB));
        let req = headers
            .iter()
            .fold(Request::builder().method(method).uri("/runs/x"), |r, (k, v)| r.header(k, *v));
        server.router().oneshot(req.body(Body::empty()).unwrap()).await.unwrap()
    }

    #[tokio::test]
    async fn embedded_head_matches_compressed_get() {
        let gzip = [(header::ACCEPT_ENCODING, "gzip")];
        for method in [Method::GET, Method::HEAD] {
            let res = web_request(method, &gzip).await;
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(res.headers()[header::CONTENT_ENCODING], "gzip");
            assert_eq!(res.headers()[header::ETAG], "W/\"i1\"");
            assert_eq!(res.headers()[header::CACHE_CONTROL], "no-cache");
            assert!(res.headers().get_all(header::VARY).iter().any(|v| v == "accept-encoding"));
        }
        let plain = web_request(Method::HEAD, &[]).await;
        assert!(plain.headers().get(header::CONTENT_ENCODING).is_none());
        assert_eq!(plain.headers()[header::CONTENT_LENGTH], WEB[0].bytes.len().to_string());

        let nm = web_request(
            Method::GET,
            &[(header::IF_NONE_MATCH, "W/\"i1\""), (header::ACCEPT_ENCODING, "gzip")],
        )
        .await;
        assert_eq!(nm.status(), StatusCode::NOT_MODIFIED);
        assert!(nm.headers().get_all(header::VARY).iter().any(|v| v == "accept-encoding"));
    }

    /// Guards the trade of [`GZIP_LEVEL`]: the fastest level answers these metrics with 19% of their size.
    #[tokio::test]
    async fn gzip_keeps_json_answers_small() {
        let router = Server::new(Arc::new(MockStore::new()), Options::default()).router();
        let mut sizes = Vec::new();
        for encoding in ["identity", "gzip"] {
            let req = Request::builder()
                .uri("/api/runs/run_1a01/metrics")
                .header(header::ACCEPT_ENCODING, encoding)
                .body(Body::empty())
                .unwrap();
            let res = router.clone().oneshot(req).await.unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(res.headers().contains_key(header::CONTENT_ENCODING), encoding == "gzip");
            sizes.push(axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap().len());
        }
        assert!(sizes[0] > 100_000 && sizes[1] * 100 < sizes[0] * 15, "{sizes:?}");
    }

    #[tokio::test]
    async fn plain_http_connections_send_small_writes_at_once() {
        let mut listener = no_delay(TcpListener::bind("127.0.0.1:0").await.unwrap());
        let client = TcpStream::connect(listener.local_addr().unwrap());
        let (client, (tcp, _)) = tokio::join!(client, listener.accept());
        assert!(client.is_ok() && tcp.nodelay().unwrap());
    }

    #[test]
    fn loopback_origins() {
        let ok = |s: &str| is_loopback_origin(&HeaderValue::from_str(s).unwrap());
        for s in ["http://localhost:5173", "http://127.0.0.1:7878", "http://[::1]:5173", "https://localhost"]
        {
            assert!(ok(s), "{s}");
        }
        for s in ["http://localhost.evil.com", "https://example.com", "null"] {
            assert!(!ok(s), "{s}");
        }
    }
}
