//! One owner per data dir: exclusive OS lock on `<data dir>/serve.lock` plus a `<data dir>/serve.json` URL hint
//! verified against `/api/system`.

use std::fs::{File, OpenOptions, TryLockError};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::output::{CliError, ExitCode};

/// Validates `--tls-ca` / `FOLO_TLS_CA` upfront (`usage` on empty/malformed PEM, `path_not_found` if missing).
pub(crate) fn load_tls_ca(path: Option<&Path>) -> Result<Option<folo_client::TlsCa>, CliError> {
    let Some(ca) = path else { return Ok(None) };
    if ca.as_os_str().is_empty() {
        return Err(CliError::new(ExitCode::Usage, "usage", "--tls-ca must not be empty")
            .hint("pass the path to a PEM CA certificate file to --tls-ca (or FOLO_TLS_CA)"));
    }
    folo_client::TlsCa::from_file(ca).map(Some).map_err(|e| {
        let (exit, code) = if e.is_not_found() {
            (ExitCode::NotFound, "path_not_found")
        } else {
            (ExitCode::Usage, "usage")
        };
        CliError::new(exit, code, e.to_string())
            .hint("pass a readable PEM X.509 CA certificate file to --tls-ca (or FOLO_TLS_CA)")
    })
}

/// Local connectable URL for `addr`, mapping wildcard hosts (`0.0.0.0`, `::`) to loopback (`127.0.0.1`, `[::1]`).
pub fn local_url(addr: SocketAddr, tls: bool) -> String {
    let scheme = if tls { "https" } else { "http" };
    match addr.ip() {
        IpAddr::V4(v4) if v4.is_unspecified() => format!("{scheme}://127.0.0.1:{}", addr.port()),
        IpAddr::V6(v6) if v6.is_unspecified() => format!("{scheme}://[::1]:{}", addr.port()),
        _ => format!("{scheme}://{addr}"),
    }
}

fn normalize_local_url(url: String) -> String {
    let Some((scheme, rest)) = url.split_once("://") else { return url };
    if let Some(port) = rest.strip_prefix("0.0.0.0:") {
        format!("{scheme}://127.0.0.1:{port}")
    } else if let Some(port) = rest.strip_prefix("[::]:") {
        format!("{scheme}://[::1]:{port}")
    } else {
        url
    }
}

/// Exclusive data-dir lock held until dropped; dropping also removes `serve.json`.
pub struct ServeLock {
    _file: File,
    info: PathBuf,
}

/// Outcome of [`acquire`].
pub enum Acquire {
    /// This process now owns the data dir.
    Held(ServeLock),
    /// Another process holds the lock; `url` is its advertised address, if present.
    InUse { url: Option<String> },
}

/// Takes `dir`'s serve lock (creating `dir` when missing) without blocking.
pub fn acquire(dir: &Path) -> std::io::Result<Acquire> {
    std::fs::create_dir_all(dir)?;
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("serve.lock"))?;
    let info = dir.join("serve.json");
    match file.try_lock() {
        Ok(()) => {
            let _ = std::fs::remove_file(&info);
            Ok(Acquire::Held(ServeLock { _file: file, info }))
        }
        Err(TryLockError::WouldBlock) => {
            let url = std::fs::read(&info)
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| v["url"].as_str().map(str::to_string))
                .map(normalize_local_url);
            Ok(Acquire::InUse { url })
        }
        Err(TryLockError::Error(e)) => Err(e),
    }
}

impl ServeLock {
    /// Atomically writes `{ url, pid }` to `serve.json`.
    pub fn publish(&self, url: &str) -> std::io::Result<()> {
        let body = serde_json::json!({ "url": url, "pid": std::process::id() });
        let tmp = self.info.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&body).expect("json"))?;
        folo_nn::io::rename_over(&tmp, &self.info)
    }
}

impl Drop for ServeLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.info);
    }
}

const SERVES_TIMEOUT: Duration = Duration::from_secs(20);

/// Returns true when the server at `url` reports serving `dir` via `/api/system`.
pub fn serves(url: &str, dir: &Path, token: Option<&str>, tls_ca: Option<&folo_client::TlsCa>) -> bool {
    serves_within(url, dir, token, tls_ca, SERVES_TIMEOUT)
}

fn serves_within(
    url: &str,
    dir: &Path,
    token: Option<&str>,
    tls_ca: Option<&folo_client::TlsCa>,
    timeout: Duration,
) -> bool {
    let connect = Duration::from_secs(3);
    let mut client = match tls_ca {
        Some(ca) => folo_client::Client::with_tls_ca(url, connect, timeout, ca),
        None => folo_client::Client::with_timeouts(url, connect, timeout),
    };
    if let Some(token) = token {
        client = client.token(token);
    }
    client
        .get::<folo_api::SystemResponse>("/system")
        .ok()
        .and_then(|s| s.data_dir)
        .is_some_and(|d| same_dir(Path::new(&d), dir))
}

/// True when `a` and `b` resolve to the same path.
pub fn same_dir(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    #[test]
    fn a_second_server_sees_the_first_and_its_address() {
        let dir = TestDir::new("serve-lock");
        let Acquire::Held(first) = acquire(dir.path()).unwrap() else { panic!("the first takes the lock") };
        assert!(matches!(acquire(dir.path()).unwrap(), Acquire::InUse { url: None }));
        first.publish("http://127.0.0.1:4242").unwrap();
        assert!(
            matches!(acquire(dir.path()).unwrap(), Acquire::InUse { url: Some(u) } if u == "http://127.0.0.1:4242")
        );
        drop(first);
        assert!(!dir.path().join("serve.json").exists());
        assert!(matches!(acquire(dir.path()).unwrap(), Acquire::Held(_)));
    }

    #[test]
    fn a_stale_address_is_dropped_by_the_next_owner() {
        let dir = TestDir::new("serve-lock-stale");
        std::fs::write(dir.path().join("serve.json"), r#"{"url":"http://127.0.0.1:1"}"#).unwrap();
        let Acquire::Held(_lock) = acquire(dir.path()).unwrap() else { panic!("free") };
        assert!(!dir.path().join("serve.json").exists());
    }

    fn slow_server(dir: &Path, delay: Duration) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let body = serde_json::json!({
            "cpu": { "name": "c", "threads": 1, "util": 0 }, "memory": { "used_bytes": 1, "total_bytes": 2 },
            "gpus": [], "data_dir": folo_api::json::path(dir),
        })
        .to_string();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 4096]);
            std::thread::sleep(delay);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        });
        url
    }

    #[test]
    fn a_slow_answer_still_serves_within_the_wait() {
        let dir = TestDir::new("serve-lock-slow");
        let ms = Duration::from_millis;
        assert!(!serves_within(&slow_server(dir.path(), ms(300)), dir.path(), None, None, ms(50)));
        assert!(serves_within(&slow_server(dir.path(), ms(300)), dir.path(), None, None, ms(5000)));
    }

    #[test]
    fn wildcard_bind_addresses_publish_loopback_urls() {
        let scoped = SocketAddr::V6(std::net::SocketAddrV6::new("fe80::1234".parse().unwrap(), 8080, 0, 7));
        for (addr, tls, want) in [
            ("0.0.0.0:8080".parse().unwrap(), false, "http://127.0.0.1:8080"),
            ("[::]:8080".parse().unwrap(), false, "http://[::1]:8080"),
            ("127.0.0.1:8080".parse().unwrap(), false, "http://127.0.0.1:8080"),
            ("[::1]:8080".parse().unwrap(), false, "http://[::1]:8080"),
            ("192.168.1.5:8080".parse().unwrap(), false, "http://192.168.1.5:8080"),
            (scoped, false, "http://[fe80::1234%7]:8080"),
            ("0.0.0.0:8080".parse().unwrap(), true, "https://127.0.0.1:8080"),
            ("[::]:8080".parse().unwrap(), true, "https://[::1]:8080"),
            ("127.0.0.1:8080".parse().unwrap(), true, "https://127.0.0.1:8080"),
            (scoped, true, "https://[fe80::1234%7]:8080"),
        ] {
            assert_eq!(local_url(addr, tls), want);
        }
    }

    #[test]
    fn acquire_normalizes_wildcard_urls_from_older_servers() {
        let dir = TestDir::new("serve-lock-wildcard-read");
        let Acquire::Held(_first) = acquire(dir.path()).unwrap() else { panic!("the first takes the lock") };
        for (stored, want) in [
            ("http://0.0.0.0:4242", "http://127.0.0.1:4242"),
            ("https://0.0.0.0:4242", "https://127.0.0.1:4242"),
            ("http://[::]:4242", "http://[::1]:4242"),
            ("https://[::]:4242", "https://[::1]:4242"),
            ("http://127.0.0.1:4242", "http://127.0.0.1:4242"),
            ("http://192.168.1.5:4242", "http://192.168.1.5:4242"),
            ("http://[fe80::1234%7]:4242", "http://[fe80::1234%7]:4242"),
        ] {
            std::fs::write(
                dir.path().join("serve.json"),
                serde_json::to_vec(&serde_json::json!({ "url": stored, "pid": 1 })).unwrap(),
            )
            .unwrap();
            assert!(
                matches!(acquire(dir.path()).unwrap(), Acquire::InUse { url: Some(u) } if u == want),
                "stored={stored}"
            );
        }
    }
}
