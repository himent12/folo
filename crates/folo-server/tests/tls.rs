//! End-to-end native TLS tests for `Server::serve_tls`: HTTPS API calls with `--token`, untrusted CA rejection,
//! plaintext client isolation, stalled handshake isolation, SSE streaming over HTTPS, and graceful shutdown.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use folo_server::api::{DatasetList, Health, SystemResponse};
use folo_server::{MockStore, Options, Server, TlsConfig, Token};
use folo_test_support::TestDir;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, ServerName};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const SECRET: &str = "tls-worker-secret-99";
const TIMEOUT: Duration = Duration::from_secs(5);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_tls_handles_https_auth_plaintext_clients_sse_and_graceful_shutdown() {
    let dir = TestDir::new("server-tls-e2e");
    let params = rcgen::CertificateParams::new(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let key = rcgen::KeyPair::generate().unwrap();
    let (cert_pem, key_pem) = (params.self_signed(&key).unwrap().pem(), key.serialize_pem());
    let (cert_path, key_path) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&cert_path, &cert_pem).unwrap();
    std::fs::write(&key_path, &key_pem).unwrap();

    let tls = TlsConfig::from_pem_files(&cert_path, &key_path).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_https = format!("https://{addr}");

    let server = Server::new(
        Arc::new(MockStore::new()),
        Options { token: Token::new(SECRET), bind: Some(addr.ip()), ..Options::default() },
    );
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let serve_task = tokio::spawn(async move {
        server
            .serve_tls(listener, tls, async move {
                let _ = stop_rx.await;
            })
            .await
    });

    // 1-3. HTTPS auth, untrusted CA, plaintext client isolation, and stalled TCP client isolation.
    let (base, cert_copy) = (base_https.clone(), cert_pem.clone());
    tokio::task::spawn_blocking(move || {
        let untrusted =
            folo_client::Client::with_timeouts(&base, TIMEOUT, Duration::from_secs(10)).token(SECRET);
        assert_eq!(untrusted.get::<Health>("/health").unwrap_err().code(), folo_client::UNREACHABLE);

        let anon = folo_client::Client::with_tls_ca_pem(
            &base,
            TIMEOUT,
            Duration::from_secs(10),
            cert_copy.as_bytes(),
        )
        .unwrap();
        let health: Health = anon.get("/health").unwrap();
        assert_eq!((health.status.as_str(), health.mock), ("ok", true));

        let unauth = anon.get::<SystemResponse>("/system").unwrap_err();
        assert_eq!(
            (unauth.status, unauth.code()),
            (Some(axum::http::StatusCode::UNAUTHORIZED), "unauthorized")
        );

        let authed = anon.token(SECRET);
        assert!(authed.get::<SystemResponse>("/system").unwrap().system.cpu.threads >= 1);
        assert!(!authed.get::<DatasetList>("/datasets").unwrap().datasets.is_empty());

        let mut plain = TcpStream::connect(addr).unwrap();
        plain.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let _ = plain.write_all(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let mut plain_resp = Vec::new();
        let _ = plain.read_to_end(&mut plain_resp);
        assert!(
            !plain_resp.starts_with(b"HTTP/1.1 200"),
            "TLS server must never answer plaintext HTTP with 200"
        );

        let _stalled = TcpStream::connect(addr).unwrap();
        assert_eq!(authed.get::<Health>("/health").unwrap().status, "ok");
    })
    .await
    .unwrap();

    // 4. Live SSE stream over HTTPS streams initial status snapshot and closes cleanly on shutdown.
    let mut roots = rustls::RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(cert_pem.as_bytes()) {
        roots.add(cert.unwrap()).unwrap();
    }
    let cfg = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let mut tls_stream = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(ServerName::from(addr.ip()), tokio::net::TcpStream::connect(addr).await.unwrap())
        .await
        .unwrap();
    let req = format!(
        "GET /api/runs/run_1a01/events HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {SECRET}\r\nAccept: \
         text/event-stream\r\n\r\n"
    );
    tls_stream.write_all(req.as_bytes()).await.unwrap();
    tls_stream.flush().await.unwrap();

    let mut reader = BufReader::new(tls_stream);
    let mut line = String::new();
    tokio::time::timeout(TIMEOUT, reader.read_line(&mut line)).await.unwrap().unwrap();
    assert!(line.starts_with("HTTP/1.1 200"), "{line:?}");

    let (mut got_ct, mut got_status) = (false, false);
    let deadline = tokio::time::Instant::now() + TIMEOUT;
    while tokio::time::Instant::now() < deadline && !got_status {
        line.clear();
        let n =
            tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line)).await.unwrap().unwrap();
        assert!(n > 0, "SSE stream closed before initial status event");
        let lower = line.to_ascii_lowercase();
        got_ct |= lower.starts_with("content-type:") && lower.contains("text/event-stream");
        got_status |= line.trim() == "event: status";
    }
    assert!(got_ct && got_status, "ct={got_ct} status={got_status}");

    // 5. Graceful shutdown drains the open SSE stream and returns from `serve_tls`.
    let _ = stop_tx.send(());
    let eof = tokio::time::timeout(TIMEOUT, async {
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            line.clear();
        }
    })
    .await;
    assert!(eof.is_ok(), "SSE stream over HTTPS did not close on shutdown");
    tokio::time::timeout(TIMEOUT, serve_task).await.expect("serve_tls shut down promptly").unwrap().unwrap();
}
