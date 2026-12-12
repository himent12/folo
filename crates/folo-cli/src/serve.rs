//! `folo serve`: HTTP + SSE API (`folo-server`) and FOLO Studio, plus shared tracing and lock-error helpers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_cli::VERSION;
use folo_server::{Cors, MockStore, Options, RealStore, Server, Store, WebSource};
use serde_json::json;

use crate::cli::ServeArgs;
use crate::output::{CliError, ExitCode, Out};
use crate::{data_dir, default_data_dir, serve_lock};

/// The web app folder used when `--web-dir` is not given and nothing is embedded.
pub(crate) const DEFAULT_WEB_DIR: &str = "web/dist";

/// Resolves the static Studio source: explicit `--web-dir`, else embedded Studio, else `web/dist`.
pub(crate) fn resolve_web(web_dir: Option<PathBuf>) -> WebSource {
    match web_dir {
        Some(dir) => WebSource::Dir(dir),
        None if folo_server::web::embedded().is_some() => WebSource::Embedded,
        None => WebSource::Dir(PathBuf::from(DEFAULT_WEB_DIR)),
    }
}

pub(crate) fn init_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let ansi = std::io::IsTerminal::is_terminal(&std::io::stderr());
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(ansi)
        .try_init();
}

pub(crate) fn serve(args: ServeArgs, out: Out) -> Result<(), CliError> {
    init_tracing();
    let precision: folo_vision::Precision = args
        .precision
        .parse()
        .map_err(|e: folo_vision::Error| CliError::new(ExitCode::Usage, "usage", e.to_string()))?;
    let tls = load_tls(&args)?;
    let tls_enabled = tls.is_some();
    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let data_dir = if args.mock {
        args.data_dir.clone().unwrap_or_else(default_data_dir)
    } else {
        data_dir(args.data_dir.clone())?
    };
    let serve_lock = if args.mock {
        None
    } else {
        match serve_lock::acquire(&data_dir) {
            Ok(serve_lock::Acquire::Held(lock)) => Some(lock),
            Ok(serve_lock::Acquire::InUse { url }) => {
                out.record(&json!({
                    "event": "data_dir_in_use",
                    "data_dir": crate::output::record_path(&data_dir),
                    "url": url,
                }));
                return Err(data_dir_in_use(&data_dir, url.as_deref()));
            }
            Err(e) => return Err(data_dir_lock_failed(&data_dir, e)),
        }
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| CliError::new(ExitCode::Runtime, "runtime", format!("could not start tokio: {e}")))?;
    runtime.block_on(async move {
        let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((args.host.as_str(), args.port))
            .await
            .map_err(|e| host_lookup_failed(&args.host, args.port, e))?
            .collect();
        if addrs.is_empty() {
            return Err(host_lookup_failed(
                &args.host,
                args.port,
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "no socket addresses returned"),
            ));
        }
        let listener = tokio::net::TcpListener::bind(addrs.as_slice())
            .await
            .map_err(|e| bind_failed(&args.host, args.port, e))?;
        let addr = listener
            .local_addr()
            .map_err(|e| CliError::new(ExitCode::Runtime, "bind_failed", e.to_string()))?;
        let listen = ListenUrls::from_bind(&args.host, addr, tls_enabled);
        if let Some(lock) = &serve_lock
            && let Err(e) = lock.publish(&listen.url)
        {
            tracing::warn!("could not record the address in the data dir: {e}");
        }
        if !args.mock {
            RealStore::check_layout(&data_dir)
                .map_err(|m| CliError::new(ExitCode::Runtime, "serve_failed", m))?;
        }
        let store: Arc<dyn Store> = if args.mock {
            Arc::new(MockStore::new())
        } else {
            Arc::new(
                RealStore::open(data_dir.clone())
                    .colab_swarm_worker(
                        args.token.as_ref().is_some_and(|s| !s.trim().is_empty())
                            && std::env::var("FOLO_COLAB_SWARM_WORKER").as_deref() == Ok("1"),
                    )
                    .device(args.device.clone())
                    .precision(precision)
                    .published_weights(folo_api::weights::cache_dir()),
            )
        };
        let web = resolve_web(args.web_dir.clone());
        let (web_dir, web_ready) = match &web {
            WebSource::Dir(dir) => (Some(dir.clone()), folo_server::web_dir_ready(dir)),
            _ => (None, true),
        };
        let cors = if args.cors_any { Cors::Any } else { Cors::Loopback };
        let token = args.token.clone().and_then(folo_server::Token::new);
        let token_set = token.is_some();
        let server = Server::new(
            store,
            Options {
                web: web.clone(),
                cors,
                token,
                bind: Some(addr.ip()),
                allow_hosts: args.allow_host.clone(),
            },
        );
        out.human(listen.banner_line(args.mock));
        out.human(format!("  API:    {}/api/health", listen.url));
        match &web_dir {
            None => out.human(format!("  Studio: {}/  (embedded)", listen.url)),
            Some(dir) if web_ready => {
                out.human(format!("  Studio: {}/  (from {})", listen.url, folo_api::json::path(dir)))
            }
            Some(dir) => out.human(format!(
                "  Studio: not built ({} has no index.html); build web/ or use the Vite dev server on :5173",
                folo_api::json::path(dir)
            )),
        }
        if !args.mock {
            out.human(format!("  Data:   {}", folo_api::json::path(&data_dir)));
        }
        if tls_enabled {
            out.human("  TLS:    enabled");
        }
        if token_set {
            out.human("  Token:  required on /api (Authorization: Bearer)");
        }
        out.human("Press Ctrl+C to stop.");
        out.record(&listen.listening_record(args.mock, web_dir.as_deref(), web_ready, &data_dir, token_set));
        let served = match tls {
            Some(tls) => server.serve_tls(listener, tls, folo_server::shutdown_signal()).await,
            None => server.serve(listener, folo_server::shutdown_signal()).await,
        };
        served.map_err(|e| CliError::new(ExitCode::Runtime, "serve_failed", e.to_string()))?;
        out.record(&json!({ "event": "stopped" }));
        out.human("Stopped.");
        Ok(())
    })
}

fn load_tls(args: &ServeArgs) -> Result<Option<folo_server::TlsConfig>, CliError> {
    for (flag, env, desc, path) in [
        ("--tls-cert", "FOLO_TLS_CERT", "PEM certificate chain", &args.tls_cert),
        ("--tls-key", "FOLO_TLS_KEY", "PEM private key", &args.tls_key),
    ] {
        if path.as_ref().is_some_and(|p| p.as_os_str().is_empty()) {
            return Err(CliError::new(ExitCode::Usage, "usage", format!("{flag} must not be empty"))
                .hint(format!("pass the path to a {desc} file to {flag} (or {env})")));
        }
    }
    let pair_hint = "pass both --tls-cert and --tls-key (or FOLO_TLS_CERT and FOLO_TLS_KEY)";
    match (&args.tls_cert, &args.tls_key) {
        (None, None) => Ok(None),
        (Some(_), None) => {
            Err(CliError::new(ExitCode::Usage, "usage", "--tls-cert requires --tls-key").hint(pair_hint))
        }
        (None, Some(_)) => {
            Err(CliError::new(ExitCode::Usage, "usage", "--tls-key requires --tls-cert").hint(pair_hint))
        }
        (Some(cert), Some(key)) => folo_server::TlsConfig::from_pem_files(cert, key).map(Some).map_err(|e| {
            let (exit, code) = if e.is_not_found() {
                (ExitCode::NotFound, "path_not_found")
            } else {
                (ExitCode::Runtime, "serve_failed")
            };
            CliError::new(exit, code, e.to_string()).hint(e.hint())
        }),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ListenUrls {
    url: String,
    bind: String,
    show_bind: bool,
    tls: bool,
}

impl ListenUrls {
    fn from_bind(host: &str, addr: std::net::SocketAddr, tls: bool) -> Self {
        let host = host.trim();
        let is_dns = !host.is_empty()
            && !host.starts_with('[')
            && !host.contains('%')
            && host.parse::<std::net::IpAddr>().is_err();
        let (url, show_bind) = if tls && is_dns {
            (format!("https://{host}:{}", addr.port()), true)
        } else {
            (serve_lock::local_url(addr, tls), addr.ip().is_unspecified())
        };
        Self { url, bind: addr.to_string(), show_bind, tls }
    }

    #[cfg(test)]
    fn from_addr(addr: std::net::SocketAddr, tls: bool) -> Self {
        Self::from_bind(&addr.ip().to_string(), addr, tls)
    }

    fn banner_line(&self, mock: bool) -> String {
        let mode = if mock { "mock data" } else { "the real store" };
        if self.show_bind {
            format!("FOLO {VERSION} serving {mode} on {} (bound to {})", self.url, self.bind)
        } else {
            format!("FOLO {VERSION} serving {mode} on {}", self.url)
        }
    }

    fn listening_record(
        &self,
        mock: bool,
        web_dir: Option<&Path>,
        web_ready: bool,
        data_dir: &Path,
        token: bool,
    ) -> serde_json::Value {
        json!({
            "event": "listening",
            "url": self.url,
            "bind": self.bind,
            "api": format!("{}/api", self.url),
            "mock": mock,
            "web_source": if web_dir.is_some() { "dir" } else { "embedded" },
            "web_dir": web_dir.map(crate::output::record_path),
            "web_ready": web_ready,
            "data_dir": (!mock).then(|| crate::output::record_path(data_dir)),
            "token": token,
            "tls": self.tls,
        })
    }
}

/// Another process owns `dir`; `url` is where it listens when known.
pub(crate) fn data_dir_in_use(dir: &Path, url: Option<&str>) -> CliError {
    let hint = match url {
        Some(url) => format!("a folo serve listens on {url}; use that one, or pass another --data-dir"),
        None => "stop the other folo serve or folo mcp first, or pass another --data-dir".into(),
    };
    CliError::new(
        ExitCode::Runtime,
        "data_dir_in_use",
        format!("another FOLO process is using {}", folo_api::json::path(dir)),
    )
    .hint(hint)
}

/// Acquiring the data dir's lock failed with an OS error.
pub(crate) fn data_dir_lock_failed(dir: &Path, e: std::io::Error) -> CliError {
    let lock = folo_api::json::path(dir.join("serve.lock"));
    CliError::new(ExitCode::Runtime, "data_dir_lock_failed", format!("could not lock {lock}: {e}"))
        .hint("the data dir must be writable and support file locks; pass another --data-dir")
}

fn host_lookup_failed(host: &str, port: u16, e: std::io::Error) -> CliError {
    CliError::new(ExitCode::Runtime, "bind_failed", format!("could not bind {host}:{port}: {e}")).hint(
        "could not resolve --host; pass an IP address or resolvable hostname (e.g. 127.0.0.1 or 0.0.0.0)",
    )
}

fn bind_failed(host: &str, port: u16, e: std::io::Error) -> CliError {
    use std::io::ErrorKind;
    let hint = match e.kind() {
        ErrorKind::AddrInUse => "is another `folo serve` running? pick another --port (0 chooses a free one)",
        ErrorKind::AddrNotAvailable => {
            "that --host address is not assigned to this machine; use 127.0.0.1 (local) or 0.0.0.0 (all interfaces)"
        }
        ErrorKind::PermissionDenied if (1..1024).contains(&port) => {
            "permission denied for this privileged port; pick a port >= 1024 (0 chooses a free one) or check --host"
        }
        ErrorKind::PermissionDenied => {
            "permission denied (the port may be reserved or exclusively bound, or the address disallowed); pick another --port (0 chooses a free one) or check --host"
        }
        _ => "check --host and --port (e.g. --host 127.0.0.1 --port 0 chooses a free local port)",
    };
    CliError::new(ExitCode::Runtime, "bind_failed", format!("could not bind {host}:{port}: {e}")).hint(hint)
}

#[cfg(test)]
mod tests {
    use std::io::{Error, ErrorKind};

    use super::*;

    #[test]
    fn bind_failed_distinguishes_port_and_host_errors() {
        let cases: &[(CliError, &[&str], &[&str])] = &[
            (
                bind_failed("127.0.0.1", 7878, Error::new(ErrorKind::AddrInUse, "in use")),
                &["--port"],
                &["--host"],
            ),
            (
                bind_failed("203.0.113.1", 0, Error::new(ErrorKind::AddrNotAvailable, "not local")),
                &["--host"],
                &["--port"],
            ),
            (
                host_lookup_failed("no-such-host.invalid", 7878, Error::other("lookup")),
                &["resolve --host"],
                &["--port"],
            ),
            (
                bind_failed("127.0.0.1", 80, Error::new(ErrorKind::PermissionDenied, "denied")),
                &["privileged port", ">= 1024"],
                &[],
            ),
            (
                bind_failed("127.0.0.1", 7878, Error::new(ErrorKind::PermissionDenied, "denied")),
                &["exclusively bound"],
                &[">= 1024"],
            ),
            (
                bind_failed("localhost", 7878, Error::other("too many open files")),
                &["--host", "--port"],
                &["resolve --host"],
            ),
        ];
        for (err, must, forbid) in cases {
            assert_eq!(err.code, "bind_failed");
            let h = err.hint.as_deref().unwrap();
            for s in *must {
                assert!(h.contains(s), "missing {s:?} in {h}");
            }
            for s in *forbid {
                assert!(!h.contains(s), "unexpected {s:?} in {h}");
            }
        }
    }

    #[test]
    fn listen_urls_expose_loopback_for_wildcards_and_preserve_explicit_hosts() {
        let data = Path::new("data");
        for (host, addr, tls, mock, want_url, want_bind, show_bind) in [
            ("0.0.0.0", "0.0.0.0:7878", false, false, "http://127.0.0.1:7878", "0.0.0.0:7878", true),
            ("::", "[::]:7878", false, true, "http://[::1]:7878", "[::]:7878", true),
            ("0.0.0.0", "0.0.0.0:7878", true, false, "https://127.0.0.1:7878", "0.0.0.0:7878", true),
            ("localhost", "[::1]:7878", true, false, "https://localhost:7878", "[::1]:7878", true),
            ("127.0.0.1", "127.0.0.1:7878", false, false, "http://127.0.0.1:7878", "127.0.0.1:7878", false),
            ("::1", "[::1]:7878", false, false, "http://[::1]:7878", "[::1]:7878", false),
            (
                "192.168.1.5",
                "192.168.1.5:7878",
                false,
                false,
                "http://192.168.1.5:7878",
                "192.168.1.5:7878",
                false,
            ),
        ] {
            let l = ListenUrls::from_bind(host, addr.parse().unwrap(), tls);
            assert_eq!(
                (l.show_bind, l.url.as_str(), l.bind.as_str()),
                (show_bind, want_url, want_bind),
                "{host} {addr}"
            );
            let mode = if mock { "mock data" } else { "the real store" };
            let want_banner = if show_bind {
                format!("FOLO {VERSION} serving {mode} on {want_url} (bound to {want_bind})")
            } else {
                format!("FOLO {VERSION} serving {mode} on {want_url}")
            };
            assert_eq!(l.banner_line(mock), want_banner);
            let rec = l.listening_record(mock, None, true, data, tls);
            assert_eq!(
                (&rec["url"], &rec["api"], &rec["bind"], &rec["tls"]),
                (&json!(want_url), &json!(format!("{want_url}/api")), &json!(want_bind), &json!(tls))
            );
        }

        let scoped =
            std::net::SocketAddr::V6(std::net::SocketAddrV6::new("fe80::1234".parse().unwrap(), 7878, 0, 7));
        let l = ListenUrls::from_addr(scoped, false);
        assert_eq!(
            (l.show_bind, l.url.as_str(), l.bind.as_str()),
            (false, "http://[fe80::1234%7]:7878", "[fe80::1234%7]:7878")
        );
        assert!(!l.banner_line(false).contains("bound to"));
    }
}
