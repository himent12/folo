//! `folo mcp`: Model Context Protocol server over stdio (`docs/MCP.md`), built on `rmcp` and `folo-server`'s
//! [`folo_server::Store`] (embedded [`RealStore`]/[`MockStore`] or HTTP [`proxy::HttpStore`]).

/// Projects matching fields from `$src` into struct `$dst`, optionally adding explicit overrides after `;`.
macro_rules! map_fields {
    ($src:expr => $($dst:ident)::+ { $($f:ident),* $(,)?; $($k:ident $(: $v:expr)?),* $(,)? }) => {
        $($dst)::+ { $($f: $src.$f,)* $($k $(: $v)?,)* }
    };
    ($src:expr => $($dst:ident)::+ { $($f:ident),* $(,)? }) => {
        $($dst)::+ { $($f: $src.$f),* }
    };
}
pub(crate) use map_fields;

macro_rules! bail_if {
    ($cond:expr, $err:expr $(,)?) => {
        if $cond {
            return Err($err);
        }
    };
}

/// Generate thin forwarding or expression-bodied functions/methods without repetitive braces.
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
    ($(#[$m:meta])* $vis:vis async fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis async fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis async fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis async fn $name($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis async fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis async fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
}

mod batch_cache;
pub mod bench;
mod confine;
mod errors;
pub mod label;
mod paths;
mod prompts;
pub mod proxy;
mod render;
mod resources;
mod server;
mod stdio;
#[cfg(test)]
mod test_support;
mod tools;
pub mod types;

use std::path::PathBuf;
use std::sync::Arc;

use folo_server::{MockStore, RealStore};
use rmcp::ServiceExt;
use rmcp::service::ServerInitializeError;

pub use server::{FoloMcp, VERSIONS};
pub use tools::{first_unreadable_split, is_confirmed_coco_annotation};

/// Server options (the `folo mcp` flags).
#[derive(Clone, Debug)]
pub struct Options {
    /// Where FOLO writes, and the base of relative input paths.
    pub data_dir: PathBuf,
    /// Hide and reject mutating tools.
    pub read_only: bool,
    /// Only read input paths inside `data_dir`.
    pub confine: bool,
    /// Embedded mode: the real store's inference and validation device (`auto`, `cpu`, `gpu:<n>`).
    pub device: String,
    /// Embedded mode: the `folo weights` cache whose downloaded published weights list as models.
    pub published_weights: Option<PathBuf>,
}

/// Where tool calls go.
#[derive(Clone)]
pub enum Backend {
    /// The real store on `data_dir` (embedded mode).
    Real,
    /// Deterministic mock data (`--mock`).
    Mock,
    /// A running `folo serve` (`--server`).
    Proxy {
        /// Its base URL, `http://` or `https://`.
        url: String,
        /// The token it was started with (`--token`), if any.
        token: Option<String>,
        /// Optional validated custom CA bundle for `https://` servers (`--tls-ca`).
        tls_ca: Option<folo_client::TlsCa>,
    },
}

// Not derived: the token must not reach a log through `{:?}`.
impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backend::Real => f.write_str("Real"),
            Backend::Mock => f.write_str("Mock"),
            Backend::Proxy { url, token, tls_ca } => f
                .debug_struct("Proxy")
                .field("url", url)
                .field("token", &token.is_some())
                .field("tls_ca", &tls_ca.is_some())
                .finish(),
        }
    }
}

/// The tools as `{ name, description, mutating, inputSchema, outputSchema }` (for `folo describe`).
pub fn describe_tools() -> serde_json::Value {
    tools::describe()
}

/// Opens the embedded [`RealStore`] configured by `opts`, skipping `Benches::open` when `--confine` is set.
pub(crate) fn open_real_store(opts: &Options) -> RealStore {
    let mut store = if opts.confine {
        RealStore::open_without_benches(opts.data_dir.clone())
    } else {
        RealStore::open(opts.data_dir.clone())
    }
    .device(opts.device.clone());
    if let Some(dir) = &opts.published_weights {
        store = store.published_weights(dir);
    }
    if let Some(ms) = std::env::var("FOLO_DATASET_RECHECK_MS").ok().and_then(|v| v.parse().ok()) {
        store = store.recheck_every(std::time::Duration::from_millis(ms));
    }
    store
}

/// Builds the server for `backend`, installing the process-wide read guard when `--confine` is set.
pub fn build(backend: Backend, opts: Options) -> Result<FoloMcp, String> {
    if opts.confine {
        let policy = paths::PathPolicy { data_dir: opts.data_dir.clone(), confine: true };
        confine::install_read_guard(&policy).map_err(|e| e.body.message)?;
    }
    Ok(match backend {
        Backend::Real => FoloMcp::new(Arc::new(open_real_store(&opts)), None, opts),
        Backend::Mock => FoloMcp::new(Arc::new(MockStore::new()), None, opts),
        Backend::Proxy { url, token, tls_ca } => {
            folo_client::check_base_url(&url).map_err(|why| {
                format!("--server (or FOLO_SERVER) must be a valid http:// or https:// URL of a `folo serve` ({why})")
            })?;
            let http = Arc::new(proxy::HttpStore::with_tls_ca(&url, token.as_deref(), tls_ca.as_ref()));
            FoloMcp::new(http.clone(), Some(http), opts)
        }
    })
}

/// Serves MCP on stdin / stdout until disconnect or `shutdown`, then stops session runs and shuts down embedded stores.
pub async fn serve_stdio(
    server: FoloMcp,
    shutdown: impl std::future::Future<Output = ()> + Send,
) -> Result<(), String> {
    let transport = (tokio::io::stdin(), stdio::ErrorIdWriter::new(tokio::io::stdout()));
    match server.clone().serve(transport).await {
        Ok(running) => tokio::select! {
            r = running.waiting() => if let Err(e) = r { tracing::warn!("MCP service task failed: {e}"); },
            _ = shutdown => tracing::info!("shutting down"),
        },
        Err(ServerInitializeError::ConnectionClosed(_)) => {}
        Err(e) => tracing::warn!("MCP session ended during startup: {e}"),
    }
    server.stop_session_runs().await;
    server.shutdown_store().await;
    Ok(())
}
