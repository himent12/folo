//! Native TLS configuration and HTTPS serving for `folo serve` (`rustls` + `aws-lc-rs`).

use std::fmt;
use std::future::Future;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_rustls::TlsAcceptor;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Why loading or validating a TLS certificate / key pair failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsErrorKind {
    /// Certificate file does not exist.
    CertNotFound,
    /// Private key file does not exist.
    KeyNotFound,
    /// Certificate file could not be read.
    CertRead,
    /// Private key file could not be read.
    KeyRead,
    /// Certificate PEM is malformed, empty, or invalid X.509 DER.
    InvalidCert,
    /// Private key PEM is malformed, missing, ambiguous, or unsupported.
    InvalidKey,
    /// Private key does not match the end-entity certificate.
    CertKeyMismatch,
    /// Other TLS server configuration failure.
    Config,
}

/// Error loading or validating TLS credentials (never contains private key material).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsError {
    kind: TlsErrorKind,
    message: String,
    hint: &'static str,
}

impl TlsError {
    fn new(kind: TlsErrorKind, message: impl Into<String>, hint: &'static str) -> Self {
        Self { kind, message: message.into(), hint }
    }
    /// Failure category.
    pub fn kind(&self) -> TlsErrorKind {
        self.kind
    }
    /// Actionable recovery hint.
    pub fn hint(&self) -> &'static str {
        self.hint
    }
    /// True when the certificate or key file does not exist.
    pub fn is_not_found(&self) -> bool {
        matches!(self.kind, TlsErrorKind::CertNotFound | TlsErrorKind::KeyNotFound)
    }
}

impl fmt::Display for TlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TlsError {}

/// Validated TLS server configuration for [`crate::Server::serve_tls`].
#[derive(Clone)]
pub struct TlsConfig {
    server: Arc<rustls::ServerConfig>,
}

impl fmt::Debug for TlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TlsConfig(..)")
    }
}

impl TlsConfig {
    /// Reads and validates a PEM certificate chain and matching private key from disk.
    pub fn from_pem_files(cert_path: &Path, key_path: &Path) -> Result<Self, TlsError> {
        let (cert_label, key_label) = (folo_api::json::path(cert_path), folo_api::json::path(key_path));
        let cert_pem = std::fs::read(cert_path).map_err(|e| read_error(e, &cert_label, true))?;
        let key_pem = std::fs::read(key_path).map_err(|e| read_error(e, &key_label, false))?;
        Self::from_pem_labeled(&cert_pem, &key_pem, &cert_label, &key_label)
    }

    /// Parses and validates a PEM certificate chain and matching private key from memory.
    pub fn from_pem(cert_pem: &[u8], key_pem: &[u8]) -> Result<Self, TlsError> {
        Self::from_pem_labeled(cert_pem, key_pem, "TLS certificate", "TLS private key")
    }

    fn from_pem_labeled(
        cert_pem: &[u8],
        key_pem: &[u8],
        cert_label: &str,
        key_label: &str,
    ) -> Result<Self, TlsError> {
        let certs = parse_certs(cert_pem, cert_label)?;
        let key = parse_key(key_pem, key_label)?;
        let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| {
            TlsError::new(
                TlsErrorKind::Config,
                format!("could not initialize TLS protocol versions: {e}"),
                "check your TLS certificate and key configuration",
            )
        })?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| map_rustls_error(e, cert_label, key_label))?;
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Self { server: Arc::new(config) })
    }

    pub(crate) fn server_config(&self) -> Arc<rustls::ServerConfig> {
        Arc::clone(&self.server)
    }
}

fn read_error(e: std::io::Error, label: &str, is_cert: bool) -> TlsError {
    let what = if is_cert { "certificate" } else { "private key" };
    match (e.kind() == ErrorKind::NotFound, is_cert) {
        (true, true) => TlsError::new(
            TlsErrorKind::CertNotFound,
            format!("TLS {what} file '{label}' does not exist"),
            "pass an existing PEM certificate chain file to --tls-cert (or FOLO_TLS_CERT)",
        ),
        (true, false) => TlsError::new(
            TlsErrorKind::KeyNotFound,
            format!("TLS {what} file '{label}' does not exist"),
            "pass an existing PEM private key file to --tls-key (or FOLO_TLS_KEY)",
        ),
        (false, true) => TlsError::new(
            TlsErrorKind::CertRead,
            format!("could not read TLS {what} file '{label}': {e}"),
            "check that --tls-cert points to a readable PEM file",
        ),
        (false, false) => TlsError::new(
            TlsErrorKind::KeyRead,
            format!("could not read TLS {what} file '{label}': {e}"),
            "check that --tls-key points to a readable PEM file",
        ),
    }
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

fn parse_certs(pem: &[u8], label: &str) -> Result<Vec<CertificateDer<'static>>, TlsError> {
    let certs: Vec<_> = CertificateDer::pem_slice_iter(pem)
        .map(|item| {
            item.map_err(|e| {
                TlsError::new(
                    TlsErrorKind::InvalidCert,
                    format!("invalid PEM certificate in '{label}': {}", describe_pem_error(&e)),
                    "provide a valid PEM-encoded X.509 certificate chain (-----BEGIN CERTIFICATE-----) to --tls-cert",
                )
            })
        })
        .collect::<Result<_, _>>()?;
    if certs.is_empty() {
        return Err(TlsError::new(
            TlsErrorKind::InvalidCert,
            format!("no PEM certificates found in '{label}'"),
            "provide a PEM-encoded X.509 certificate chain (-----BEGIN CERTIFICATE-----) to --tls-cert",
        ));
    }
    let mut store = rustls::RootCertStore::empty();
    for (idx, cert) in certs.iter().enumerate() {
        store.add(cert.clone()).map_err(|e| {
            TlsError::new(
                TlsErrorKind::InvalidCert,
                format!("certificate #{} in '{label}' is not valid X.509 DER: {e}", idx + 1),
                "provide a valid PEM-encoded X.509 certificate chain to --tls-cert",
            )
        })?;
    }
    Ok(certs)
}

fn parse_key(pem: &[u8], label: &str) -> Result<PrivateKeyDer<'static>, TlsError> {
    let mut keys: Vec<_> = PrivateKeyDer::pem_slice_iter(pem)
        .map(|item| {
            item.map_err(|e| {
                TlsError::new(
                    TlsErrorKind::InvalidKey,
                    format!("invalid PEM private key in '{label}': {}", describe_pem_error(&e)),
                    "provide a valid unencrypted PKCS#8, PKCS#1, or SEC1 PEM private key to --tls-key",
                )
            })
        })
        .collect::<Result<_, _>>()?;
    match keys.len() {
        0 => Err(TlsError::new(
            TlsErrorKind::InvalidKey,
            format!("no PEM private key found in '{label}'"),
            "provide an unencrypted PEM private key (PRIVATE KEY, RSA PRIVATE KEY, or EC PRIVATE KEY) to --tls-key",
        )),
        1 => Ok(keys.pop().expect("len == 1")),
        n => Err(TlsError::new(
            TlsErrorKind::InvalidKey,
            format!("expected a single PEM private key in '{label}', found {n}"),
            "keep only one private key in the file passed to --tls-key",
        )),
    }
}

fn map_rustls_error(e: rustls::Error, cert_label: &str, key_label: &str) -> TlsError {
    match e {
        rustls::Error::InconsistentKeys(_) => TlsError::new(
            TlsErrorKind::CertKeyMismatch,
            format!("TLS certificate '{cert_label}' and private key '{key_label}' do not match"),
            "verify that --tls-cert and --tls-key come from the same key pair",
        ),
        rustls::Error::InvalidCertificate(err) => TlsError::new(
            TlsErrorKind::InvalidCert,
            format!("TLS certificate '{cert_label}' is invalid: {err}"),
            "provide a valid X.509 certificate chain in PEM format to --tls-cert",
        ),
        other => TlsError::new(
            TlsErrorKind::InvalidKey,
            format!("could not use TLS certificate '{cert_label}' with private key '{key_label}': {other}"),
            "verify that --tls-cert is a valid X.509 certificate and --tls-key is a supported unencrypted RSA, ECDSA, or Ed25519 key",
        ),
    }
}

async fn wait_shutdown(rx: &mut watch::Receiver<bool>) {
    while !*rx.borrow_and_update() && rx.changed().await.is_ok() {}
}

fn is_connection_error(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        ErrorKind::ConnectionRefused | ErrorKind::ConnectionAborted | ErrorKind::ConnectionReset
    )
}

pub(crate) async fn serve_tls(
    listener: TcpListener,
    router: Router,
    tls: TlsConfig,
    shutdown: Arc<watch::Sender<bool>>,
    signal: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let (acceptor, graceful) = (TlsAcceptor::from(tls.server_config()), GracefulShutdown::new());
    tokio::pin!(signal);
    loop {
        let (tcp, peer) = tokio::select! {
            biased;
            _ = &mut signal => {
                tracing::info!("shutting down");
                shutdown.send_replace(true);
                break;
            }
            accepted = listener.accept() => match accepted {
                Ok(conn) => conn,
                Err(e) if is_connection_error(&e) => continue,
                Err(e) => {
                    tracing::error!(error = %e, "TLS accept error; retrying");
                    tokio::select! {
                        biased;
                        _ = &mut signal => {
                            tracing::info!("shutting down");
                            shutdown.send_replace(true);
                            break;
                        }
                        _ = tokio::time::sleep(Duration::from_secs(1)) => continue,
                    }
                }
            }
        };
        let _ = tcp.set_nodelay(true);
        let (acceptor, router, watcher, mut conn_shutdown) =
            (acceptor.clone(), router.clone(), graceful.watcher(), shutdown.subscribe());
        tokio::spawn(async move {
            let tls_stream = tokio::select! {
                biased;
                _ = wait_shutdown(&mut conn_shutdown) => return,
                res = tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(tcp)) => match res {
                    Ok(Ok(stream)) => stream,
                    Ok(Err(e)) => { tracing::debug!(%peer, error = %e, "TLS handshake failed"); return; }
                    Err(_) => { tracing::debug!(%peer, "TLS handshake timed out"); return; }
                },
            };
            let conn = hyper::server::conn::http1::Builder::new()
                .timer(TokioTimer::new())
                .serve_connection(TokioIo::new(tls_stream), TowerToHyperService::new(router));
            if let Err(e) = watcher.watch(conn).await {
                tracing::debug!(%peer, error = %e, "HTTPS connection ended");
            }
        });
    }
    drop(listener);
    graceful.shutdown().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    fn generate_self_signed(host: &str) -> (String, String) {
        let cert = rcgen::generate_simple_self_signed(vec![host.into()]).unwrap();
        (cert.cert.pem(), cert.signing_key.serialize_pem())
    }

    #[test]
    fn loads_valid_pem_pair_and_redacts_debug() {
        let dir = TestDir::new("tls-valid");
        let (cert_pem, key_pem) = generate_self_signed("localhost");
        let (cert_path, key_path, combined) =
            (dir.join("cert.pem"), dir.join("key.pem"), dir.join("combined.pem"));
        std::fs::write(&cert_path, &cert_pem).unwrap();
        std::fs::write(&key_path, &key_pem).unwrap();
        std::fs::write(&combined, format!("{cert_pem}\n{key_pem}")).unwrap();

        let cfg = TlsConfig::from_pem_files(&cert_path, &key_path).unwrap();
        assert_eq!(format!("{cfg:?}"), "TlsConfig(..)");
        TlsConfig::from_pem_files(&combined, &combined).unwrap();
    }

    #[test]
    fn rejects_missing_empty_malformed_and_mismatched_credentials() {
        let dir = TestDir::new("tls-errors");
        let ((cert_a, key_a), (cert_b, key_b)) =
            (generate_self_signed("localhost"), generate_self_signed("localhost"));
        let (cert_a_path, key_a_path, key_b_path) =
            (dir.join("cert-a.pem"), dir.join("key-a.pem"), dir.join("key-b.pem"));
        std::fs::write(&cert_a_path, &cert_a).unwrap();
        std::fs::write(&key_a_path, &key_a).unwrap();
        std::fs::write(&key_b_path, &key_b).unwrap();

        let err = TlsConfig::from_pem_files(&dir.join("missing.pem"), &key_a_path).unwrap_err();
        assert!(err.kind() == TlsErrorKind::CertNotFound && err.is_not_found());
        let err = TlsConfig::from_pem_files(&cert_a_path, &dir.join("missing-key.pem")).unwrap_err();
        assert!(err.kind() == TlsErrorKind::KeyNotFound && err.is_not_found());

        let subdir = dir.join("subdir");
        std::fs::create_dir(&subdir).unwrap();
        let err = TlsConfig::from_pem_files(&subdir, &key_a_path).unwrap_err();
        assert!(err.kind() == TlsErrorKind::CertRead && !err.is_not_found());

        let bad_cert = b"-----BEGIN CERTIFICATE-----\n!!!not-base64!!!\n-----END CERTIFICATE-----\n";
        let bad_key = b"-----BEGIN PRIVATE KEY-----\n!!!not-base64!!!\n-----END PRIVATE KEY-----\n";
        assert_eq!(
            TlsConfig::from_pem(b"not a pem", key_a.as_bytes()).unwrap_err().kind(),
            TlsErrorKind::InvalidCert
        );
        assert_eq!(
            TlsConfig::from_pem(cert_a.as_bytes(), b"not a key").unwrap_err().kind(),
            TlsErrorKind::InvalidKey
        );
        assert_eq!(
            TlsConfig::from_pem(bad_cert, key_a.as_bytes()).unwrap_err().kind(),
            TlsErrorKind::InvalidCert
        );
        assert_eq!(
            TlsConfig::from_pem(cert_a.as_bytes(), bad_key).unwrap_err().kind(),
            TlsErrorKind::InvalidKey
        );

        let err = TlsConfig::from_pem(cert_a.as_bytes(), format!("{key_a}\n{key_b}").as_bytes()).unwrap_err();
        assert!(err.kind() == TlsErrorKind::InvalidKey && err.to_string().contains("found 2"));

        let err = TlsConfig::from_pem_files(&cert_a_path, &key_b_path).unwrap_err();
        assert!(err.kind() == TlsErrorKind::CertKeyMismatch && err.to_string().contains("do not match"));
        assert!(!err.to_string().contains(&key_b));
        TlsConfig::from_pem(cert_b.as_bytes(), key_b.as_bytes()).unwrap();
    }

    #[test]
    fn malformed_pem_never_leaks_private_key_bytes() {
        let (cert_a, _) = generate_self_signed("localhost");
        let sentinel = "SUPERSECRETKEYPAYLOAD9876543210";
        for bad in [
            format!("-----BEGIN PRIVATE KEY-----{sentinel}-----END PRIVATE KEY-----"),
            format!("-----BEGIN PRIVATE KEY-----{sentinel}\n-----END PRIVATE KEY-----\n"),
        ] {
            for (c, k, kind) in [
                (cert_a.as_bytes().to_vec(), bad.as_bytes().to_vec(), TlsErrorKind::InvalidKey),
                (format!("{cert_a}\n{bad}").into_bytes(), bad.as_bytes().to_vec(), TlsErrorKind::InvalidCert),
            ] {
                let err = TlsConfig::from_pem(&c, &k).unwrap_err();
                assert_eq!(err.kind(), kind);
                let msg = format!("{err} {err:?}");
                assert!(!msg.contains(sentinel) && !msg.contains("83, 85, 80, 69, 82"), "leaked: {msg}");
            }
        }
    }

    #[test]
    fn validates_full_certificate_chain_and_trailing_pem_blocks() {
        let ca_key = rcgen::KeyPair::generate().unwrap();
        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();
        let ca_issuer = rcgen::Issuer::new(ca_params, ca_key);

        let leaf_key = rcgen::KeyPair::generate().unwrap();
        let leaf_cert = rcgen::CertificateParams::new(vec!["localhost".into()])
            .unwrap()
            .signed_by(&leaf_key, &ca_issuer)
            .unwrap();
        let leaf_key_pem = leaf_key.serialize_pem();

        TlsConfig::from_pem(
            format!("{}\n{}", leaf_cert.pem(), ca_cert.pem()).as_bytes(),
            leaf_key_pem.as_bytes(),
        )
        .unwrap();
        let bad_chain =
            format!("{}\n-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n", leaf_cert.pem());
        let err = TlsConfig::from_pem(bad_chain.as_bytes(), leaf_key_pem.as_bytes()).unwrap_err();
        assert!(err.kind() == TlsErrorKind::InvalidCert && err.to_string().contains("#2"));

        let trailing_bad = format!(
            "{}\n-----BEGIN CERTIFICATE-----\n!!!bad!!!\n-----END CERTIFICATE-----\n",
            leaf_cert.pem()
        );
        assert_eq!(
            TlsConfig::from_pem(trailing_bad.as_bytes(), leaf_key_pem.as_bytes()).unwrap_err().kind(),
            TlsErrorKind::InvalidCert
        );
    }

    #[test]
    fn negotiates_hybrid_x25519_mlkem768_with_folo_client() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let (cert_pem, key_pem) = generate_self_signed("127.0.0.1");
        let tls = TlsConfig::from_pem(cert_pem.as_bytes(), key_pem.as_bytes()).unwrap();
        let server_cfg = tls.server_config();
        assert_eq!(
            server_cfg.crypto_provider().kx_groups.first().map(|g| g.name()),
            Some(rustls::NamedGroup::X25519MLKEM768),
            "TlsConfig must prefer hybrid X25519MLKEM768 key exchange"
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().unwrap();
            let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = tcp.set_write_timeout(Some(Duration::from_secs(5)));
            let conn = rustls::ServerConnection::new(server_cfg).unwrap();
            let mut stream = rustls::StreamOwned::new(conn, tcp);
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req).unwrap();
            let kx = stream.conn.negotiated_key_exchange_group().map(|g| g.name());
            let body = br#"{"status":"ok","version":"0.1.0","mock":true}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
            stream.flush().unwrap();
            kx
        });

        let client = folo_client::Client::with_tls_ca_pem(
            &format!("https://{addr}"),
            Duration::from_secs(5),
            Duration::from_secs(5),
            cert_pem.as_bytes(),
        )
        .unwrap();
        let health: folo_api::Health = client.get("/health").unwrap();
        assert_eq!(health.status, "ok");
        assert_eq!(
            srv.join().unwrap(),
            Some(rustls::NamedGroup::X25519MLKEM768),
            "folo_client -> TlsConfig handshake must negotiate hybrid X25519MLKEM768"
        );
    }
}
