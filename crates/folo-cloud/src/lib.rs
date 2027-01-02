//! Cloud compute providers (docs/CLOUD.md).
//!
//! A [`Provider`] is a kind of compute FOLO can train on: it checks a connection's credentials, lists what the
//! connection can run on ([`folo_api::CloudOffer`]) and, when it provisions, launches, looks up and terminates
//! instances whose only job is to run `folo serve` (the *worker*, started by [`bootstrap`]). Everything after
//! that (uploading the dataset, starting the run, mirroring it, collecting the weights, the instance ledger) is
//! provider-agnostic and lives in `folo_server::cloud`, which talks to the worker through `folo-client`.
//!
//! This crate has no engine and no server dependencies: a provider is HTTP calls and a little mapping.
//!
//! Providers: [`runpod::RunPod`] (GPU pods rented per run), [`colab::Colab`] (Google Colab API GPU runtimes
//! using your Colab / Google AI Ultra compute units), [`gcp::Gcp`] (Google Compute Engine GPU VMs with native
//! HTTPS), and [`remote::Remote`] (a FOLO server that already runs). [`providers`] lists them; adding one is a
//! type implementing [`Provider`] and a line there.

use std::collections::BTreeMap;
use std::sync::Arc;

use folo_api::{CloudField, CloudOffer, CloudProvider};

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

pub mod bootstrap;
pub mod colab;
#[cfg(test)]
mod fixture;
pub mod gcp;
mod google_auth;
mod http;
pub mod remote;
pub mod runpod;

/// The port a worker's `folo serve` listens on inside its instance.
pub const WORKER_PORT: u16 = 7878;
/// Overrides where workers download `install.sh` and the release archive from ([`worker_base_url`]).
pub const WORKER_BASE_URL_ENV: &str = "FOLO_CLOUD_WORKER_BASE_URL";
/// The connection field with the same job as [`WORKER_BASE_URL_ENV`], for one connection.
pub const WORKER_BASE_URL_FIELD: &str = "worker_base_url";
/// Where GitHub serves the files of FOLO's releases: followed by the tag.
const RELEASES: &str = "https://github.com/himent12/folo/releases/download/";
/// Custom PEM CA certificate file for `https://` `remote` workers (self-signed or private CA).
pub const TLS_CA_ENV: &str = "FOLO_TLS_CA";
/// The platform every worker runs on: the release archive an instance installs is `folo-<this>.tar.gz`.
pub const WORKER_TARGET: &str = "x86_64-unknown-linux-gnu";
/// Credentials shorter than this are not blanked out of text ([`scrub`]): it would shred ordinary words, and real
/// keys and tokens are far longer.
pub(crate) const MIN_SECRET_CHARS: usize = 8;

/// Reads and validates the custom PEM CA bundle from [`TLS_CA_ENV`], if set and non-empty.
pub fn tls_ca_from_env() -> Result<Option<folo_client::TlsCa>> {
    tls_ca_from_os(std::env::var_os(TLS_CA_ENV).as_deref())
}

/// Reads and validates the custom PEM CA bundle from an environment value (`None` or empty means unset).
pub fn tls_ca_from_os(raw: Option<&std::ffi::OsStr>) -> Result<Option<folo_client::TlsCa>> {
    let Some(raw) = raw.filter(|r| !r.is_empty()) else { return Ok(None) };
    folo_client::TlsCa::from_file(std::path::Path::new(raw))
        .map(Some)
        .map_err(|e| Error::new(ErrorKind::Invalid, format!("{TLS_CA_ENV}: {e}")))
}

/// Where a worker of this FOLO version downloads `install.sh` and `folo-<target>.tar.gz` from: the connection's
/// `worker_base_url`, else `$FOLO_CLOUD_WORKER_BASE_URL`, else the GitHub release of `version` (the version of the
/// control plane, so both ends speak the same API). Without a trailing slash.
pub fn worker_base_url(values: &Values, version: &str) -> String {
    let from_env = std::env::var(WORKER_BASE_URL_ENV).ok();
    let chosen = values.get(WORKER_BASE_URL_FIELD).map(str::to_string).or(from_env);
    match chosen.as_deref().map(|u| u.trim().trim_end_matches('/')) {
        Some(u) if !u.is_empty() => u.to_string(),
        _ => format!("{RELEASES}v{version}"),
    }
}

/// Whether an instance could install FOLO from a place ([`worker_download`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerDownload {
    /// `install.sh` and the archive's checksum are served there.
    Found,
    /// The place answers and says a file is not there (a release that is not published, a private repository, a
    /// mistyped URL: any `4xx` but those that blame the moment, `408`, `425` and `429`): an instance launched now
    /// would fail its setup.
    Missing {
        /// The file asked for.
        url: String,
        /// The HTTP status it was answered with.
        status: u16,
    },
    /// This machine got no usable answer (no connection, a server error). The instance may still reach the place
    /// (a mirror inside its network), so this is not a reason to refuse a launch.
    Unknown(String),
}

impl WorkerDownload {
    /// What to tell the user when the download is [`WorkerDownload::Missing`]: what answered what, and the way out.
    pub fn problem(&self) -> Option<String> {
        let WorkerDownload::Missing { url, status } = self else { return None };
        Some(format!(
            "instances cannot install FOLO: {url} answers {status} (the release is not published, or its \
             repository is private). Give the connection a worker download URL, or set {WORKER_BASE_URL_ENV}"
        ))
    }
}

/// Asks `base_url` ([`worker_base_url`]) for the two small files every install starts with, `install.sh` and the
/// archive's `.sha256`, as an instance would: without credentials. Two short requests.
pub fn worker_download(base_url: &str) -> WorkerDownload {
    let base = base_url.trim_end_matches('/');
    for file in ["install.sh".to_string(), format!("folo-{WORKER_TARGET}.tar.gz.sha256")] {
        let url = format!("{base}/{file}");
        match http::status_of(&url) {
            Ok(200..=299) => {}
            Ok(status @ (408 | 425 | 429)) => {
                return WorkerDownload::Unknown(format!("{url} answers {status}"));
            }
            Ok(status @ 400..=499) => return WorkerDownload::Missing { url, status },
            Ok(status) => return WorkerDownload::Unknown(format!("{url} answers {status}")),
            Err(e) => return WorkerDownload::Unknown(format!("{url} does not answer ({e})")),
        }
    }
    WorkerDownload::Found
}

/// Replaces ASCII percent-encoded `encoded` in `text` with `"[redacted]"`, matching `%XX` hex digits
/// case-insensitively while keeping literal credential characters case-sensitive.
fn replace_percent_encoded(text: &str, encoded: &str) -> String {
    let (hay, pat) = (text.as_bytes(), encoded.as_bytes());
    if pat.is_empty() || hay.len() < pat.len() {
        return text.to_string();
    }
    let matches_at = |start: usize| {
        let mut j = 0;
        while j < pat.len() {
            let (h, p) = (hay[start + j], pat[j]);
            if p == b'%' && j + 2 < pat.len() {
                if h != b'%'
                    || !hay[start + j + 1].eq_ignore_ascii_case(&pat[j + 1])
                    || !hay[start + j + 2].eq_ignore_ascii_case(&pat[j + 2])
                {
                    return false;
                }
                j += 3;
            } else if h != p {
                return false;
            } else {
                j += 1;
            }
        }
        true
    };
    let (mut out, mut copied, mut i) = (String::with_capacity(text.len()), 0, 0);
    while i + pat.len() <= hay.len() {
        if matches_at(i) {
            out.push_str(&text[copied..i]);
            out.push_str("[redacted]");
            i += pat.len();
            copied = i;
        } else {
            i += 1;
        }
    }
    if copied == 0 { text.to_string() } else { out + &text[copied..] }
}

/// `text`, made for a person (an error message, a log line, a name shown) from what a provider or a server
/// answered, with every one of `secrets` of at least [`MIN_SECRET_CHARS`] characters (both raw and
/// percent-encoded with any hex-escape casing) replaced by `[redacted]`. Never applied to a value that is used
/// again (an id, a reference): those are kept as they came.
pub fn scrub<'a>(text: &str, secrets: impl IntoIterator<Item = &'a str>) -> String {
    secrets.into_iter().filter(|s| s.chars().count() >= MIN_SECRET_CHARS).fold(text.to_string(), |t, s| {
        let t = t.replace(s, "[redacted]");
        let encoded = folo_client::encode(s);
        if encoded != s { replace_percent_encoded(&t, &encoded) } else { t }
    })
}

/// What went wrong with a provider request, by who has to act.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The provider rejected the credentials (`cloud_auth_failed`).
    Auth,
    /// The provider understood and said no: no capacity for the offer, no balance, a quota (`cloud_refused`).
    Refused,
    /// The provider's API does not answer, or answers with a server error or something unexpected (`cloud_unavailable`). Worth trying again.
    Unavailable,
    /// The connection has no such offer (`offer_not_found`).
    NoOffer,
    /// A connection value is missing or malformed (`invalid_body`).
    Invalid,
    /// An instance could not become a worker: FOLO cannot be installed on it (`cloud_boot_failed`). Nothing was launched.
    NoWorker,
}

/// A failed provider request. The message never contains a credential.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    /// Who has to act.
    pub kind: ErrorKind,
    /// What happened, for people.
    pub message: String,
}

impl Error {
    /// An error of `kind`.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Error {
        Error { kind, message: message.into() }
    }

    /// The stable API code (`folo_api::codes`) this error is reported under.
    pub fn code(&self) -> &'static str {
        match self.kind {
            ErrorKind::Auth => "cloud_auth_failed",
            ErrorKind::Refused => "cloud_refused",
            ErrorKind::Unavailable => "cloud_unavailable",
            ErrorKind::NoOffer => "offer_not_found",
            ErrorKind::Invalid => "invalid_body",
            ErrorKind::NoWorker => "cloud_boot_failed",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// `Result` of a provider call.
pub type Result<T> = std::result::Result<T, Error>;

/// A connection's values by [`folo_api::CloudField::key`]: credentials and settings. Empty values count as missing.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Values(BTreeMap<String, String>);

// Not derived: values are credentials, which must not reach a log through `{:?}`.
impl std::fmt::Debug for Values {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.0.keys()).finish()
    }
}

impl From<BTreeMap<String, String>> for Values {
    fn from(map: BTreeMap<String, String>) -> Values {
        Values(
            map.into_iter().map(|(k, v)| (k, v.trim().to_string())).filter(|(_, v)| !v.is_empty()).collect(),
        )
    }
}

impl Values {
    delegate_methods! {
        /// The value of `key`, if it was given.
        pub fn get(&self, key: &str) -> Option<&str> => self.0.get(key).map(String::as_str);
        /// The value of `key`, or an [`ErrorKind::Invalid`] error naming it.
        pub fn require(&self, key: &str) -> Result<&str> => self.get(key).ok_or_else(|| Error::new(ErrorKind::Invalid, format!("`{key}` is required")));
        /// Every value, for the connection file.
        pub fn as_map(&self) -> &BTreeMap<String, String> => &self.0;
    }
}

/// Who a connection's credentials belong to ([`Provider::check`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Account {
    /// How the provider names the account (an email, a host).
    pub label: Option<String>,
    /// Its balance in US dollars, where the provider reports one.
    pub balance_usd: Option<f64>,
    /// Something the user should know about a working connection (an unencrypted URL).
    pub note: Option<String>,
}

/// A FOLO server and the token it takes.
#[derive(Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// Base URL, e.g. `https://abc123-7878.proxy.runpod.net`.
    pub url: String,
    /// Its `--token` (empty: none).
    pub token: String,
}

// Not derived: the token must not reach a log through `{:?}`.
impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Endpoint").field("url", &self.url).finish_non_exhaustive()
    }
}

impl Endpoint {
    /// A client of the worker.
    pub fn client(&self) -> folo_client::Client {
        folo_client::Client::new(&self.url).token(self.token.clone())
    }
}

/// What to launch ([`Provider::launch`]).
#[derive(Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    /// The instance's name at the provider, unique to this launch (`folo-<run id>-<nonce>`): [`Provider::find`]
    /// looks instances up by it after a crash.
    pub name: String,
    /// The offer to launch ([`CloudOffer::id`]).
    pub offer_id: String,
    /// Disk in GB.
    pub disk_gb: u32,
    /// The token the worker's `folo serve` must require.
    pub token: String,
    /// The instance terminates itself this many seconds after it starts, where the provider can ([`CloudProvider::self_terminates`]).
    pub lifetime_s: u64,
    /// Where the worker downloads FOLO from ([`worker_base_url`]).
    pub worker_base_url: String,
}

// Not derived: the token must not reach a log through `{:?}`.
impl std::fmt::Debug for LaunchSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LaunchSpec")
            .field("name", &self.name)
            .field("offer_id", &self.offer_id)
            .field("disk_gb", &self.disk_gb)
            .field("lifetime_s", &self.lifetime_s)
            .field("worker_base_url", &self.worker_base_url)
            .finish_non_exhaustive()
    }
}

/// Where an instance is, as the provider sees it ([`Provider::state`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstanceState {
    /// The provider has it and it is not reachable yet.
    Starting,
    /// It runs and its worker port is at `url` (the worker itself may still be installing: the caller polls `/api/health`).
    Running {
        /// Base URL of the worker's API.
        url: String,
        /// Optional PEM-encoded TLS CA / self-signed server certificate for this instance (e.g. GCE native TLS).
        tls_ca_pem: Option<String>,
    },
    /// The provider still has it, but it no longer runs and will not come back by itself (its container exited or failed). It may still be billed for its disk: terminate it.
    Stopped,
    /// The provider no longer has it (terminated, or it never existed).
    Gone,
}

impl InstanceState {
    delegate_methods! {
        /// A running worker reachable at `url` with the default public TLS roots.
        pub fn running(url: impl Into<String>) -> InstanceState => InstanceState::Running { url: url.into(), tls_ca_pem: None };
        /// True when the provider reports the instance is no longer running (`Stopped` or `Gone`): terminated, failed, or preempted.
        pub fn is_lost(&self) -> bool => matches!(self, InstanceState::Stopped | InstanceState::Gone);
    }
}

/// A kind of compute. Calls block (HTTP requests with timeouts) and are safe from any thread.
///
/// Errors never contain a credential, and implementations never log one.
pub trait Provider: Send + Sync {
    /// Its id, name and connection fields.
    fn info(&self) -> CloudProvider;
    /// Checks `values` against the provider: [`ErrorKind::Invalid`] when one is missing or malformed (before any request), [`ErrorKind::Auth`] when the provider rejects them.
    fn check(&self, values: &Values) -> Result<Account>;
    /// What the connection can run on now, cheapest first (offers without a price first).
    fn offers(&self, values: &Values) -> Result<Vec<CloudOffer>>;
    delegate_methods! {
        /// For a provider that does not provision ([`CloudProvider::provisions`] false): the worker that already runs. `None` for providers that launch instances.
        fn fixed_endpoint(&self, _values: &Values) -> Option<Endpoint> => None;
        /// Launches an instance that runs the worker ([`bootstrap::script`]) and returns the provider's id of it.
        fn launch(&self, _values: &Values, _spec: &LaunchSpec) -> Result<String> => Err(self.does_not_provision());
        /// Whether this connection can provision a group of dedicated Colab workers.
        fn supports_swarm(&self) -> bool => false;
        /// Checks the account's paid compute units before starting or continuing a Colab swarm.
        fn check_swarm_balance(&self, _values: &Values) -> Result<()> => Err(Error::new(ErrorKind::Invalid, "swarm training requires Google Colab"));
        /// Launches a dedicated Colab worker. Check cancellation while polling an allocation.
        /// An unresolved allocation must return `Unavailable` so the ledger keeps looking for it.
        fn launch_swarm_worker(&self, _values: &Values, _spec: &LaunchSpec, _cancelled: &dyn Fn() -> bool) -> Result<String> => Err(Error::new(ErrorKind::Invalid, "swarm training requires Google Colab"));
        /// Where the instance `provider_ref` is.
        fn state(&self, _values: &Values, _provider_ref: &str) -> Result<InstanceState> => Err(self.does_not_provision());
        /// The provider's ids of the live instances named exactly `name` (normally none or one): how a launch whose answer was lost is found again.
        fn find(&self, _values: &Values, _name: &str) -> Result<Vec<String>> => Err(self.does_not_provision());
        /// Terminates the instance `provider_ref` for good. `Ok` once the provider no longer has it, also when it was gone before the call.
        fn terminate(&self, _values: &Values, _provider_ref: &str) -> Result<()> => Err(self.does_not_provision());
        /// The error of a provisioning call on a provider that does not provision.
        #[doc(hidden)]
        fn does_not_provision(&self) -> Error => Error::new(ErrorKind::Invalid, format!("{} does not launch instances", self.info().name));
    }
}

/// Builds a [`CloudField`] for a provider's [`Provider::info`] description.
pub(crate) fn cloud_field(
    key: &str,
    label: &str,
    secret: bool,
    required: bool,
    placeholder: Option<&str>,
    help: &str,
) -> CloudField {
    CloudField {
        key: key.into(),
        label: label.into(),
        secret,
        required,
        placeholder: placeholder.map(Into::into),
        help: Some(help.into()),
    }
}

/// Shared optional `worker_base_url` connection field for provisioning providers.
pub(crate) fn worker_base_url_field(noun: &str) -> CloudField {
    cloud_field(
        WORKER_BASE_URL_FIELD,
        "Worker download URL",
        false,
        false,
        Some("https://example.com/folo"),
        &format!(
            "Where {noun} download FOLO from (install.sh and the release archive) when not the public \
             release of this version: a mirror, or your own build."
        ),
    )
}

/// Validates any explicit `worker_base_url` in `values`, resolves the effective base URL, and validates it.
pub(crate) fn checked_worker_base_url(values: &Values) -> Result<String> {
    if let Some(url) = values.get(WORKER_BASE_URL_FIELD) {
        bootstrap::check_base_url(url)?;
    }
    let base_url = worker_base_url(values, env!("CARGO_PKG_VERSION"));
    bootstrap::check_base_url(&base_url)?;
    Ok(base_url)
}

/// Why no instance can install a worker from `base_url`, or `None` when it can or nobody knows.
pub(crate) fn download_problem(enabled: bool, base_url: &str) -> Option<String> {
    enabled.then(|| development_version(base_url).or_else(|| worker_download(base_url).problem())).flatten()
}

/// The problem with the release of a development version (`0.2.0-dev`, a build of `main`): there is none. This needs
/// no request, so a launch is refused even when this machine cannot reach GitHub.
fn development_version(base_url: &str) -> Option<String> {
    let version = base_url.trim_end_matches('/').strip_prefix(RELEASES)?.strip_prefix('v')?;
    version.ends_with("-dev").then(|| {
        format!(
            "instances cannot install FOLO: {version} is a development version, which has no release. Give the \
             connection a worker download URL (`{WORKER_BASE_URL_FIELD}`), or set {WORKER_BASE_URL_ENV}"
        )
    })
}

pub(crate) fn sentence(message: &str) -> String {
    let mut chars = message.chars();
    let first = chars.next().map(|c| c.to_uppercase().collect::<String>()).unwrap_or_default();
    format!("{first}{}.", chars.as_str().trim_end_matches('.'))
}

pub(crate) fn sort_offers(offers: &mut [CloudOffer]) {
    offers.sort_by(|a, b| {
        let price = |o: &CloudOffer| o.price_per_hour.unwrap_or(0.0);
        price(a).total_cmp(&price(b)).then_with(|| a.gpu.cmp(&b.gpu)).then_with(|| a.id.cmp(&b.id))
    });
}

/// Every provider FOLO ships, in display order.
pub fn providers() -> Vec<Arc<dyn Provider>> {
    vec![
        Arc::new(runpod::RunPod::new()),
        Arc::new(colab::Colab::new()),
        Arc::new(gcp::Gcp::new()),
        Arc::new(remote::Remote::new()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Answer, Fixture, values};

    #[test]
    fn values_worker_urls_providers_and_secret_redaction() {
        let v = values(&[("api_key", "  rpa_SECRET \n"), ("worker_base_url", "  ")]);
        assert_eq!((v.get("api_key"), v.get("worker_base_url")), (Some("rpa_SECRET"), None));
        let e = v.require("worker_base_url").unwrap_err();
        assert_eq!((e.kind, e.code()), (ErrorKind::Invalid, "invalid_body"));
        assert!(e.message.contains("worker_base_url"));
        let shown = format!("{v:?}");
        assert!(shown.contains("api_key") && !shown.contains("SECRET"), "{shown}");

        let own = values(&[(WORKER_BASE_URL_FIELD, "https://mirror.example/folo/")]);
        assert_eq!(worker_base_url(&own, "0.1.0"), "https://mirror.example/folo");
        if std::env::var(WORKER_BASE_URL_ENV).is_err() {
            assert_eq!(
                worker_base_url(&Values::default(), "0.1.0"),
                "https://github.com/himent12/folo/releases/download/v0.1.0"
            );
        }

        let all = providers();
        assert_eq!(all.iter().map(|p| p.info().id).collect::<Vec<_>>(), ["runpod", "colab", "gcp", "remote"]);
        for p in &all {
            let info = p.info();
            assert!(!info.fields.is_empty(), "{}", info.id);
            for f in &info.fields {
                assert_eq!(
                    f.secret,
                    f.key.contains("key") || f.key.contains("token"),
                    "{}.{}",
                    info.id,
                    f.key
                );
            }
        }

        let ep = Endpoint { url: "https://w".into(), token: "s3cret".into() };
        let spec = crate::fixture::launch_spec("folo-run_1-ab", "o", 40, "s3cret", "https://x");
        assert!(!format!("{ep:?}").contains("s3cret") && !format!("{spec:?}").contains("s3cret"));

        let token = "tok_Ab+C/d=1234";
        let encoded = folo_client::encode(token);
        let (lower, mixed, wrong) =
            ("tok_Ab%2bC%2fd%3d1234", "tok_Ab%2BC%2fd%3D1234", "tok_ab%2bC%2fd%3d1234");
        let msg =
            format!("raw={token} upper={encoded} lower={lower} mixed={mixed} other={wrong} short=1234567");
        assert_eq!(
            scrub(&msg, [token, "1234567"]),
            format!(
                "raw=[redacted] upper=[redacted] lower=[redacted] mixed=[redacted] other={wrong} short=1234567"
            )
        );

        assert!(!InstanceState::Starting.is_lost() && !InstanceState::running("https://w").is_lost());
        assert!(InstanceState::Stopped.is_lost() && InstanceState::Gone.is_lost());

        assert!(
            tls_ca_from_os(None).unwrap().is_none()
                && tls_ca_from_os(Some(std::ffi::OsStr::new(""))).unwrap().is_none()
        );
        let dir = folo_test_support::TestDir::new("cloud-tls-ca-var");
        let bad = dir.join("bad.pem");
        std::fs::write(&bad, "not pem").unwrap();
        for p in [dir.join("missing.pem"), bad] {
            let err = tls_ca_from_os(Some(p.as_os_str())).unwrap_err();
            assert_eq!((err.kind, err.code()), (ErrorKind::Invalid, "invalid_body"));
            assert!(err.message.contains(TLS_CA_ENV), "{}", err.message);
        }
    }

    #[test]
    fn a_development_version_is_refused_without_a_request() {
        let dev = worker_base_url(
            &values(&[(WORKER_BASE_URL_FIELD, &format!("{RELEASES}v0.2.0-dev/"))]),
            "0.2.0-dev",
        );
        let problem = download_problem(true, &dev).unwrap();
        assert!(
            problem.contains("0.2.0-dev is a development version")
                && problem.contains(&format!("`{WORKER_BASE_URL_FIELD}`"))
                && problem.contains(WORKER_BASE_URL_ENV),
            "{problem}"
        );
        assert_eq!(download_problem(false, &dev), None);
        for base in ["v0.2.0", "v0.2.0-rc.1", "v0.2.0-devel"] {
            assert_eq!(development_version(&format!("{RELEASES}{base}")), None, "{base}");
        }
        // A place of one's own is asked, whatever its name.
        let f = Fixture::serve(vec![Answer::json(503, "{}")]);
        assert_eq!((download_problem(true, &f.url("/v0.2.0-dev")), f.requests().len()), (None, 1));
    }

    #[test]
    fn worker_download_tells_missing_from_unknown() {
        let ok = || Answer::json(200, "ok");
        let f = Fixture::serve(vec![ok(), ok()]);
        assert_eq!(
            (worker_download(&f.url("/v0.1.0/")), WorkerDownload::Found.problem()),
            (WorkerDownload::Found, None)
        );
        assert_eq!(
            f.requests().into_iter().map(|r| r.path).collect::<Vec<_>>(),
            ["/v0.1.0/install.sh", "/v0.1.0/folo-x86_64-unknown-linux-gnu.tar.gz.sha256"]
        );

        let f = Fixture::serve(vec![ok(), Answer::json(404, "{}")]);
        let missing = worker_download(&f.url("/v0.1.0"));
        let url = f.url("/v0.1.0/folo-x86_64-unknown-linux-gnu.tar.gz.sha256");
        assert_eq!(missing, WorkerDownload::Missing { url: url.clone(), status: 404 });
        let problem = missing.problem().unwrap();
        assert!(
            problem.contains(&format!("{url} answers 404"))
                && problem.contains("worker download URL")
                && problem.contains(WORKER_BASE_URL_ENV)
        );

        for status in [503, 408, 425, 429] {
            let f = Fixture::serve(vec![Answer::json(status, "{}")]);
            assert!(
                matches!(worker_download(&f.url("/x")), WorkerDownload::Unknown(m) if m.contains(&status.to_string()))
            );
        }
        for status in [401, 403, 410] {
            let f = Fixture::serve(vec![Answer::json(status, "{}")]);
            assert!(
                matches!(worker_download(&f.url("/x")), WorkerDownload::Missing { status: s, .. } if s == status)
            );
        }
        let unknown = worker_download(&Fixture::hang_up().url("/x"));
        assert!(
            matches!(&unknown, WorkerDownload::Unknown(m) if m.contains("does not answer"))
                && unknown.problem().is_none()
        );
        assert_eq!(Error::new(ErrorKind::NoWorker, "x").code(), "cloud_boot_failed");
    }
}
