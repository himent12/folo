//! Blocking client for a FOLO server's HTTP API (`docs/API.md`), shared by `folo mcp --server` and the cloud
//! control plane (`docs/CLOUD.md`). Paths are relative to `/api`, bodies are JSON, non-2xx answers carry the
//! `{ "error": { code, message, hint } }` envelope, and `--token` servers get `Authorization: Bearer`.

macro_rules! bail_if {
    ($cond:expr, $err:expr $(,)?) => {
        if $cond {
            return Err($err);
        }
    };
}

/// Generate thin forwarding or expression-bodied methods/functions without repetitive braces.
macro_rules! delegate_methods {
    () => {};
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] $t:tt $($rest:tt)*) => {
        delegate_methods!(@gen [$($head)*] [$($g)* $t] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
}

pub mod sse;
pub mod transfer;
pub mod world;

use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use folo_api::{ApiError, ErrorBody};
use http::header::{
    AUTHORIZATION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, ETAG, IF_MATCH, RANGE,
};
use http::{HeaderMap, StatusCode};
use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Largest response body read into memory (images, metric histories, one part of a download).
pub const MAX_BODY: u64 = 256 * 1024 * 1024;
const MAX_ERROR_BODY: u64 = 1024 * 1024;
const MIN_SECRET_CHARS: usize = 8;
const STREAM_CHUNK: usize = 64 * 1024;
/// Most memory set aside for a body before its bytes arrive.
const MAX_RESERVE: u64 = 64 * 1024 * 1024;

/// The code of an [`Error`] that never reached the server (refused, timed out, TLS failure, a cut connection).
pub const UNREACHABLE: &str = "server_unreachable";
/// The code of an answer that is not FOLO's (no error envelope): a proxy's page, or another server.
pub const NOT_FOLO: &str = "bad_gateway";

/// A failed request: the server's error envelope with its status, or a transport failure.
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    /// HTTP status of the answer; `None` when there was none ([`UNREACHABLE`]).
    pub status: Option<StatusCode>,
    /// The error, as the API reports errors.
    pub error: ApiError,
}

impl Error {
    /// True when the request got no answer, so trying again may work.
    pub fn is_unreachable(&self) -> bool {
        self.status.is_none()
    }

    /// True for a failure that may pass when retried: no answer, transient proxy/rate statuses (`408`, `429`,
    /// `502`–`504`, `520`–`524`), or a non-FOLO `404` from a proxy whose upstream port is not ready.
    pub fn is_transient(&self) -> bool {
        match self.status {
            None => true,
            Some(s) if s.as_u16() == 404 => self.error.code == NOT_FOLO,
            Some(s) => matches!(s.as_u16(), 408 | 429 | 502 | 503 | 504 | 520..=524),
        }
    }

    /// The stable error code (`folo_api::codes`).
    pub fn code(&self) -> &str {
        &self.error.code
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.error.message)
    }
}

impl std::error::Error for Error {}

/// `Result` of a [`Client`] call.
pub type Result<T> = std::result::Result<T, Error>;

/// One part of a file fetched with a `Range` request ([`Client::get_range`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// The bytes of the requested range (fewer at the end of the file).
    pub bytes: Vec<u8>,
    /// Length of the whole file.
    pub total: u64,
    /// The file's ETag, quoted as the server sent it.
    pub etag: String,
}

/// Metadata of one part streamed with a `Range` request ([`Client::get_range_to`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamedPart {
    /// Number of bytes written to the destination sink.
    pub written: u64,
    /// Length of the whole file.
    pub total: u64,
    /// The file's ETag, quoted as the server sent it.
    pub etag: String,
}

/// Why [`Client::get_range_to`] did not finish streaming a range.
#[derive(Debug)]
pub enum StreamError {
    /// The caller's stop callback returned `true` while streaming.
    Stopped,
    /// An HTTP error answer or transport failure.
    Http(Error),
    /// Writing to the destination sink failed.
    Io(std::io::Error),
}

/// Error returned when loading or validating a custom TLS CA bundle ([`TlsCa`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsCaError {
    not_found: bool,
    message: String,
}

impl TlsCaError {
    /// True when the CA file does not exist.
    pub fn is_not_found(&self) -> bool {
        self.not_found
    }
}

impl std::fmt::Display for TlsCaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TlsCaError {}

/// Shared `aws-lc-rs` crypto provider for rustls (enables hybrid post-quantum `X25519MLKEM768` key exchange).
pub fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    static PROVIDER: OnceLock<Arc<rustls::crypto::CryptoProvider>> = OnceLock::new();
    Arc::clone(PROVIDER.get_or_init(|| Arc::new(rustls::crypto::aws_lc_rs::default_provider())))
}

/// Default `ureq` TLS configuration using [`tls_crypto_provider`] (`aws-lc-rs`) and bundled WebPKI roots.
pub fn ureq_tls_config() -> ureq::tls::TlsConfig {
    ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(tls_crypto_provider())
        .build()
}

/// A validated custom PEM CA bundle for [`Client::with_tls_ca`] (self-signed or private-CA `https://` workers).
#[derive(Clone)]
pub struct TlsCa {
    certs: Arc<Vec<ureq::tls::Certificate<'static>>>,
}

impl std::fmt::Debug for TlsCa {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TlsCa").field("certs", &self.certs.len()).finish()
    }
}

impl TlsCa {
    /// Parses and validates PEM X.509 root certificate(s) from memory.
    pub fn from_pem(pem: &[u8]) -> std::result::Result<Self, String> {
        Ok(Self { certs: Arc::new(parse_ca_pem(pem)?) })
    }

    /// Reads and validates PEM X.509 root certificate(s) from `path`.
    pub fn from_file(path: &Path) -> std::result::Result<Self, TlsCaError> {
        let label = folo_api::json::path(path);
        let pem = std::fs::read(path).map_err(|e| {
            let not_found = e.kind() == std::io::ErrorKind::NotFound;
            let message = if not_found {
                format!("TLS CA file '{label}' does not exist")
            } else {
                format!("could not read TLS CA file '{label}': {e}")
            };
            TlsCaError { not_found, message }
        })?;
        let certs = parse_ca_pem(&pem).map_err(|why| TlsCaError {
            not_found: false,
            message: format!("invalid TLS CA file '{label}': {why}"),
        })?;
        Ok(Self { certs: Arc::new(certs) })
    }
}

/// A client of one FOLO server. Cheap to clone (the connection pool is shared).
#[derive(Clone)]
pub struct Client {
    base: String,
    token: Option<String>,
    agent: ureq::Agent,
    deadline: Option<Instant>,
}

// Not derived: the token must not reach a log through `{:?}`.
impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client").field("base", &self.base).field("token", &self.token.is_some()).finish()
    }
}

/// Validates that `url` is a well-formed `http://` or `https://` base URL with a non-empty host, optional
/// numeric port (`1..=65535`), no embedded credentials, no query or fragment, and no spaces or control characters.
pub fn check_base_url(url: &str) -> std::result::Result<(), String> {
    if !url.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("URL must not contain spaces or control characters".into());
    }
    let (scheme, rest) =
        url.split_once("://").ok_or_else(|| "URL must start with http:// or https://".to_string())?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return Err("URL must start with http:// or https://".into());
    }
    bail_if!(rest.contains(['?', '#']), "URL must not contain a query or fragment".into());
    let authority = rest.split('/').next().unwrap_or_default();
    bail_if!(authority.contains('@'), "URL must not contain embedded credentials".into());
    let (host, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let (h, tail) =
            after_open.split_once(']').ok_or_else(|| "URL has an invalid IPv6 host".to_string())?;
        bail_if!(h.parse::<std::net::Ipv6Addr>().is_err(), "URL has an invalid IPv6 host".into());
        let port = match tail {
            "" => None,
            s => Some(s.strip_prefix(':').ok_or_else(|| "URL has an invalid host or port".to_string())?),
        };
        (h, port)
    } else {
        match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    bail_if!(host.is_empty() || host.contains(['[', ']']), "URL is missing a host".into());
    if let Some(p) = port
        && !parse_ascii_u64(p).is_some_and(|n| (1..=u16::MAX as u64).contains(&n))
    {
        return Err("URL has an invalid port".into());
    }
    let probe = format!("{}/api/health", url.trim_end_matches('/'));
    let uri = http::Uri::try_from(probe.as_str()).map_err(|_| "URL is not a valid HTTP URI".to_string())?;
    bail_if!(uri.host().is_none_or(str::is_empty), "URL is missing a host".into());
    Ok(())
}

/// Percent-encodes one path segment or query value.
pub fn encode(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

impl Client {
    delegate_methods! {
        /// A client of the server at `base`: 5 s to connect, 10 minutes per request.
        pub fn new(base: &str) -> Client => Client::with_timeouts(base, Duration::from_secs(5), Duration::from_secs(600));
        /// [`Client::new`] with custom `connect` and whole-request timeouts.
        pub fn with_timeouts(base: &str, connect: Duration, request: Duration) -> Client => Self::build(base, connect, request, None);
        /// [`Client::with_timeouts`] trusting the validated custom CA bundle `ca` instead of the bundled web PKI roots.
        pub fn with_tls_ca(base: &str, connect: Duration, request: Duration, ca: &TlsCa) -> Client => Self::build(base, connect, request, Some(ca));
        /// [`Client::with_timeouts`] trusting the PEM root certificate(s) in `ca_pem`.
        pub fn with_tls_ca_pem(base: &str, connect: Duration, request: Duration, ca_pem: &[u8]) -> std::result::Result<Client, String> => Ok(Self::build(base, connect, request, Some(&TlsCa::from_pem(ca_pem)?)));
        /// [`Client::with_tls_ca_pem`] reading the PEM CA bundle from `ca_path`.
        pub fn with_tls_ca_file(base: &str, connect: Duration, request: Duration, ca_path: &Path) -> std::result::Result<Client, String> => Ok(Self::build(base, connect, request, Some(&TlsCa::from_file(ca_path).map_err(|e| e.to_string())?)));
    }

    fn build(base: &str, connect: Duration, request: Duration, ca: Option<&TlsCa>) -> Client {
        let mut tls = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::Rustls)
            .unversioned_rustls_crypto_provider(tls_crypto_provider());
        if let Some(ca) = ca {
            tls = tls.root_certs(ureq::tls::RootCerts::new_with_certs(&ca.certs));
        }
        let agent = agent_config(Some(connect), Some(request), tls.build()).build().into();
        Client { base: base.trim_end_matches('/').to_string(), token: None, agent, deadline: None }
    }

    /// This client with a connection pool of its own, which keeps `idle` connections open between requests instead of
    /// 3: for callers that send as many at the same time. The pool hands out the connection that was idle longest, so
    /// large uploads one after another are faster through a small one, where each soon has a warm connection.
    pub fn with_idle_connections(&self, idle: usize) -> Client {
        let (now, timeouts) = (self.agent.config(), self.agent.config().timeouts());
        let agent = agent_config(timeouts.connect, timeouts.global, now.tls_config().clone())
            .max_idle_connections_per_host(idle)
            .build();
        Client { agent: agent.into(), ..self.clone() }
    }

    /// Sends `token` as `Authorization: Bearer` (an empty token sends none).
    pub fn token(mut self, token: impl Into<String>) -> Client {
        let token = token.into();
        self.token = (!token.is_empty()).then_some(token);
        self
    }

    delegate_methods! {
        /// This client with every request ending by `deadline` (shares the connection pool).
        pub fn until(&self, deadline: Instant) -> Client => Client { deadline: Some(deadline), ..self.clone() };
        /// The server's base URL, without a trailing slash.
        pub fn base(&self) -> &str => &self.base;
        fn url(&self, path: &str) -> String => format!("{}/api{path}", self.base);
        fn make_error(status: Option<StatusCode>, code: &str, message: String, hint: Option<&str>) -> Error => Error { status, error: ApiError { code: code.into(), message, hint: hint.map(str::to_string) } };
        pub(crate) fn remaining(&self) -> Option<Duration> => self.deadline.map(|d| d.saturating_duration_since(Instant::now()).max(Duration::from_millis(1)));
    }

    fn scrub(&self, text: &str) -> String {
        match &self.token {
            Some(t) if t.chars().count() >= MIN_SECRET_CHARS => text.replace(t.as_str(), "[redacted]"),
            _ => text.to_string(),
        }
    }

    fn check_deadline(&self) -> Result<()> {
        bail_if!(
            self.deadline.is_some_and(|d| Instant::now() >= d),
            self.unreachable("request deadline exceeded")
        );
        Ok(())
    }

    fn unreachable(&self, e: impl std::fmt::Display) -> Error {
        Self::make_error(
            None,
            UNREACHABLE,
            format!("{}: {}", self.base, self.scrub(&e.to_string())),
            Some("is `folo serve` running there, and reachable from this machine?"),
        )
    }

    pub(crate) fn bad_gateway(&self, message: impl std::fmt::Display) -> Error {
        Self::make_error(
            Some(StatusCode::BAD_GATEWAY),
            NOT_FOLO,
            format!("{}: {message}", self.base),
            Some("the server may be a different FOLO version"),
        )
    }

    /// Deterministic local request errors (`Http`, `BadUri`) map to non-transient `400 bad_request`; network,
    /// DNS, TLS, and timeout errors remain transient [`UNREACHABLE`].
    fn transport_error(&self, e: ureq::Error) -> Error {
        match e {
            ureq::Error::Http(_) | ureq::Error::BadUri(_) => Self::make_error(
                Some(StatusCode::BAD_REQUEST),
                "bad_request",
                format!("{}: {}", self.base, self.scrub(&e.to_string())),
                Some(
                    "check the server URL and token (the URL must not contain spaces or control characters, \
                     and the token must be a valid HTTP header value)",
                ),
            ),
            other => self.unreachable(other),
        }
    }

    fn auth<B>(&self, request: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        let request = match self.remaining() {
            Some(left) => request.config().timeout_global(Some(left)).build(),
            None => request,
        };
        match &self.token {
            Some(t) => request.header(AUTHORIZATION, format!("Bearer {t}")),
            None => request,
        }
    }

    fn failure(&self, status: StatusCode, bytes: &[u8]) -> Error {
        let error = match serde_json::from_slice::<ErrorBody>(bytes) {
            Ok(mut b) => {
                if let Some(t) = &self.token
                    && folo_api::codes::find(&b.error.code).is_none()
                    && b.error.code.contains(t.as_str())
                {
                    b.error.code = NOT_FOLO.into();
                }
                b.error.message = self.scrub(&b.error.message);
                b.error.hint = b.error.hint.map(|h| self.scrub(&h));
                b.error
            }
            Err(_) => {
                let text = self.scrub(&String::from_utf8_lossy(bytes));
                let text = folo_api::codes::cap(text.trim(), 200);
                let what = if text.is_empty() { String::new() } else { format!(": {text}") };
                ApiError {
                    code: NOT_FOLO.into(),
                    message: format!("{} answered {status} without a FOLO error{what}", self.base),
                    hint: None,
                }
            }
        };
        Error { status: Some(status), error }
    }

    pub(crate) fn check_response(
        &self,
        res: std::result::Result<http::Response<ureq::Body>, ureq::Error>,
    ) -> Result<(StatusCode, HeaderMap, ureq::Body)> {
        let res = res.map_err(|e| self.transport_error(e))?;
        let (status, headers) = (res.status(), res.headers().clone());
        if status.is_success() {
            Ok((status, headers, res.into_body()))
        } else {
            Err(self.failure(status, &read_error_body(res.into_body())))
        }
    }

    fn finish(
        &self,
        res: std::result::Result<http::Response<ureq::Body>, ureq::Error>,
    ) -> Result<(HeaderMap, Vec<u8>)> {
        let (_, headers, body) = self.check_response(res)?;
        let body = body.into_with_config().limit(MAX_BODY).reader();
        let bytes =
            read_body(&headers, body, u64::MAX).map_err(|e| self.unreachable(ureq::Error::from(e)))?;
        Ok((headers, bytes))
    }

    fn parse<T: DeserializeOwned>(&self, bytes: &[u8]) -> Result<T> {
        serde_json::from_slice(bytes).map_err(|e| {
            Self::make_error(
                Some(StatusCode::BAD_GATEWAY),
                NOT_FOLO,
                format!("unexpected response from {}: {}", self.base, self.scrub(&e.to_string())),
                Some("the server may be a different FOLO version"),
            )
        })
    }

    fn call_no_body(
        &self,
        req: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    ) -> Result<(HeaderMap, Vec<u8>)> {
        self.check_deadline()?;
        self.finish(self.auth(req).call())
    }

    fn send_with_body(
        &self,
        req: ureq::RequestBuilder<ureq::typestate::WithBody>,
        content_type: &str,
        body: &[u8],
    ) -> Result<(HeaderMap, Vec<u8>)> {
        self.check_deadline()?;
        self.finish(self.auth(req).header(CONTENT_TYPE, content_type).send(body))
    }

    fn send_json<B: Serialize + ?Sized, T: DeserializeOwned>(
        &self,
        req: ureq::RequestBuilder<ureq::typestate::WithBody>,
        body: &B,
    ) -> Result<(HeaderMap, T)> {
        let json = serde_json::to_vec(body).expect("request bodies serialize");
        let (headers, b) = self.send_with_body(req, "application/json", &json)?;
        Ok((headers, self.parse(&b)?))
    }

    delegate_methods! {
        /// `GET /api{path}`, parsed.
        pub fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> => self.get_with_headers(path).map(|(_, v)| v);
        /// `GET /api{path}`, returning response headers and the parsed body.
        pub fn get_with_headers<T: DeserializeOwned>(&self, path: &str) -> Result<(HeaderMap, T)> => { let (h, b) = self.get_bytes(path)?; Ok((h, self.parse(&b)?)) };
        /// `GET /api{path}` as bytes with the answer's headers (images).
        pub fn get_bytes(&self, path: &str) -> Result<(HeaderMap, Vec<u8>)> => self.call_no_body(self.agent.get(self.url(path)));
    }

    /// `GET /api{path}` as bytes, refusing any response body larger than `max_bytes` with `413 payload_too_large`
    /// without buffering the entire oversized response into memory.
    pub fn get_bytes_limited(&self, path: &str, max_bytes: u64) -> Result<(HeaderMap, Vec<u8>)> {
        self.check_deadline()?;
        let (_, headers, body) = self.check_response(self.auth(self.agent.get(self.url(path))).call())?;
        let too_large = || {
            Self::make_error(
                Some(StatusCode::PAYLOAD_TOO_LARGE),
                "payload_too_large",
                format!("response body from {} exceeded {max_bytes}-byte limit", self.base),
                None,
            )
        };
        if !is_content_encoded(&headers)
            && header_str(&headers, CONTENT_LENGTH).and_then(parse_ascii_u64).is_some_and(|cl| cl > max_bytes)
        {
            return Err(too_large());
        }
        let limit = max_bytes.min(MAX_BODY);
        let bytes = read_body(&headers, body.into_reader(), limit.saturating_add(1))
            .map_err(|e| self.unreachable(e))?;
        bail_if!((bytes.len() as u64) > limit, too_large());
        Ok((headers, bytes))
    }

    delegate_methods! {
        /// `POST /api{path}` with a JSON body, parsed.
        pub fn post<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T> => self.post_with_headers(path, body).map(|(_, v)| v);
        /// `POST /api{path}` with a JSON body, returning response headers and the parsed body.
        pub fn post_with_headers<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<(HeaderMap, T)> => self.send_json(self.agent.post(self.url(path)), body);
        /// `POST /api{path}` without a body, parsed.
        pub fn post_empty<T: DeserializeOwned>(&self, path: &str) -> Result<T> => { self.check_deadline()?; let (_, b) = self.finish(self.auth(self.agent.post(self.url(path))).send_empty())?; self.parse(&b) };
        /// `POST /api{path}` with `body` as `content_type` (multipart forms), parsed.
        pub fn send<T: DeserializeOwned>(&self, path: &str, content_type: &str, body: &[u8]) -> Result<T> => { let (_, b) = self.send_with_body(self.agent.post(self.url(path)), content_type, body)?; self.parse(&b) };
        /// `PUT /api{path}` with `body` as `application/octet-stream` (an upload part), parsed.
        pub fn put<T: DeserializeOwned>(&self, path: &str, body: &[u8]) -> Result<T> => { let (_, b) = self.send_with_body(self.agent.put(self.url(path)), "application/octet-stream", body)?; self.parse(&b) };
        /// `PUT /api{path}` with a JSON body, parsed.
        pub fn put_json<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T> => self.send_json(self.agent.put(self.url(path)), body).map(|(_, v)| v);
        /// `DELETE /api{path}`.
        pub fn delete(&self, path: &str) -> Result<()> => self.call_no_body(self.agent.delete(self.url(path))).map(|_| ());
        /// `DELETE /api{path}` of an endpoint that answers with a body (`DELETE /api/cloud/instances/{id}`), parsed.
        pub fn delete_json<T: DeserializeOwned>(&self, path: &str) -> Result<T> => { let (_, b) = self.call_no_body(self.agent.delete(self.url(path)))?; self.parse(&b) };
    }

    /// `GET /api{path}` for `range` bytes, with `If-Match: etag` when given (`412` if replaced, `416` past EOF).
    pub fn get_range(&self, path: &str, range: Range<u64>, etag: Option<&str>) -> Result<Part> {
        let mut bytes = Vec::new();
        let meta = self.get_range_to(path, range, etag, &mut bytes, || false).map_err(|e| match e {
            StreamError::Http(e) => e,
            StreamError::Io(e) => self.unreachable(e),
            StreamError::Stopped => unreachable!("stop closure always returns false"),
        })?;
        Ok(Part { bytes, total: meta.total, etag: meta.etag })
    }

    /// `GET /api{path}` for `range` bytes, streaming directly into `out` in small chunks while polling `stop`.
    pub fn get_range_to<W: std::io::Write>(
        &self,
        path: &str,
        range: Range<u64>,
        etag: Option<&str>,
        out: &mut W,
        stop: impl Fn() -> bool,
    ) -> std::result::Result<StreamedPart, StreamError> {
        bail_if!(stop(), StreamError::Stopped);
        bail_if!(
            range.is_empty(),
            StreamError::Http(Self::make_error(
                Some(StatusCode::BAD_REQUEST),
                "bad_request",
                format!("{}: empty byte range {}..{}", self.base, range.start, range.end),
                None,
            ))
        );
        self.check_deadline().map_err(StreamError::Http)?;
        let mut req = self
            .auth(self.agent.get(self.url(path)))
            .header(RANGE, format!("bytes={}-{}", range.start, range.end - 1));
        if let Some(etag) = etag {
            req = req.header(IF_MATCH, etag);
        }
        let (status, headers, body) = self.check_response(req.call()).map_err(StreamError::Http)?;
        let etag = header_str(&headers, ETAG).unwrap_or_default().to_string();
        let declared = self.range_bounds(status, &headers, range.start).map_err(StreamError::Http)?;
        let is_partial = status == StatusCode::PARTIAL_CONTENT;
        let too_large =
            || StreamError::Http(self.unreachable(format!("response body exceeded {MAX_BODY} bytes")));
        let bad_len = |msg_206: &[u8], msg_200: &[u8]| {
            StreamError::Http(
                self.failure(StatusCode::BAD_GATEWAY, if is_partial { msg_206 } else { msg_200 }),
            )
        };
        bail_if!(declared.is_some_and(|(expected_len, _)| expected_len > MAX_BODY), too_large());

        let mut reader = body.into_reader();
        let mut buf = vec![0u8; STREAM_CHUNK];
        let mut written = 0u64;
        loop {
            bail_if!(stop(), StreamError::Stopped);
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(StreamError::Http(self.unreachable(e))),
            };
            written = written.saturating_add(n as u64);
            bail_if!(written > MAX_BODY, too_large());
            bail_if!(
                declared.is_some_and(|(expected_len, _)| written > expected_len),
                bad_len(b"206 body exceeded Content-Range length", b"response body exceeded Content-Length",)
            );
            out.write_all(&buf[..n]).map_err(StreamError::Io)?;
        }
        let total = match declared {
            Some((expected_len, _)) if written != expected_len => {
                return Err(bad_len(
                    b"206 body length did not match Content-Range",
                    b"response body length did not match Content-Length",
                ));
            }
            Some((_, total)) => total,
            None => written,
        };
        Ok(StreamedPart { written, total, etag })
    }

    fn range_bounds(
        &self,
        status: StatusCode,
        headers: &HeaderMap,
        start: u64,
    ) -> Result<Option<(u64, u64)>> {
        match status {
            StatusCode::PARTIAL_CONTENT => header_str(headers, CONTENT_RANGE)
                .and_then(|v| parse_content_range(v, start))
                .map(Some)
                .ok_or_else(|| {
                    self.failure(StatusCode::BAD_GATEWAY, b"a 206 answer with invalid Content-Range")
                }),
            _ if start == 0 => {
                if is_content_encoded(headers) {
                    return Ok(None);
                }
                match headers.get(CONTENT_LENGTH) {
                    Some(cl) => {
                        let len = cl.to_str().ok().and_then(parse_ascii_u64).ok_or_else(|| {
                            self.failure(StatusCode::BAD_GATEWAY, b"invalid Content-Length header")
                        })?;
                        Ok(Some((len, len)))
                    }
                    None => Ok(None),
                }
            }
            _ => Err(self.failure(StatusCode::BAD_GATEWAY, b"the server ignored the Range header")),
        }
    }
}

fn header_str(headers: &HeaderMap, name: http::header::HeaderName) -> Option<&str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn agent_config(
    connect: Option<Duration>,
    request: Option<Duration>,
    tls: ureq::tls::TlsConfig,
) -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    // Never follow redirects: FOLO endpoints do not redirect, and following one could hit an unexpected host.
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .timeout_connect(connect)
        .timeout_global(request)
        .tls_config(tls)
}

fn is_content_encoded(headers: &HeaderMap) -> bool {
    header_str(headers, CONTENT_ENCODING)
        .is_some_and(|v| !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("identity"))
}

/// Reads a body, but no more than `most` bytes of it, into a buffer of its declared length, so that a large one is not
/// copied each time it outgrows its buffer. The length is only the server's word, so it reserves no more than `most`,
/// and [`MAX_RESERVE`] at most.
fn read_body(headers: &HeaderMap, body: impl Read, most: u64) -> std::io::Result<Vec<u8>> {
    let declared = header_str(headers, CONTENT_LENGTH).and_then(parse_ascii_u64).unwrap_or(0);
    let mut bytes = Vec::with_capacity(declared.min(most).min(MAX_RESERVE) as usize);
    body.take(most).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn read_error_body(body: ureq::Body) -> Vec<u8> {
    let mut bytes = Vec::new();
    let _ = body.into_reader().take(MAX_ERROR_BODY).read_to_end(&mut bytes);
    bytes
}

fn describe_pem_error(e: &rustls_pki_types::pem::Error) -> &'static str {
    use rustls_pki_types::pem::Error;
    match e {
        Error::MissingSectionEnd { .. } => "missing PEM section end marker",
        Error::IllegalSectionStart { .. } => "malformed PEM section header",
        Error::Base64Decode(_) => "invalid base64 encoding",
        Error::Io(_) => "I/O error while reading PEM",
        Error::NoItemsFound => "no PEM blocks found",
        Error::SectionTooLarge => "PEM section exceeds maximum size",
        _ => "malformed PEM encoding",
    }
}

fn parse_ca_pem(pem: &[u8]) -> std::result::Result<Vec<ureq::tls::Certificate<'static>>, String> {
    let mut certs = Vec::new();
    let mut store = rustls::RootCertStore::empty();
    for item in CertificateDer::pem_slice_iter(pem) {
        let der = item.map_err(|e| format!("invalid PEM certificate: {}", describe_pem_error(&e)))?;
        let idx = certs.len() + 1;
        store
            .add(der.clone())
            .map_err(|e| format!("certificate #{idx} is not a valid X.509 trust anchor: {e}"))?;
        certs.push(ureq::tls::Certificate::from_der(der.as_ref()).to_owned());
    }
    bail_if!(certs.is_empty(), "no PEM certificates found".into());
    Ok(certs)
}

fn parse_ascii_u64(s: &str) -> Option<u64> {
    let s = s.trim();
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<u64>().ok()).flatten()
}

/// Parses `Content-Range: bytes <start>-<end>/<total>`, requiring `start == expected_start` and `start <= end < total`.
fn parse_content_range(header: &str, expected_start: u64) -> Option<(u64, u64)> {
    let (unit, spec) = header.trim().split_once(char::is_whitespace)?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return None;
    }
    let (range_part, total_part) = spec.trim().split_once('/')?;
    let (start_part, end_part) = range_part.trim().split_once('-')?;
    let (start, end, total) =
        (parse_ascii_u64(start_part)?, parse_ascii_u64(end_part)?, parse_ascii_u64(total_part)?);
    if start != expected_start || start > end || end >= total {
        return None;
    }
    Some((end.checked_sub(start)?.checked_add(1)?, total))
}

#[cfg(test)]
mod tests;
