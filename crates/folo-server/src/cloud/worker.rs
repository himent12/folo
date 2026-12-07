//! Worker HTTP client, capability check (docs/CLOUD.md), and worker-to-local history/samples conversions.

use std::time::Duration;

use folo_api::{RunEvent, RunMetrics, RunSamples, SystemResponse};
use folo_client::Client;
use serde_json::{Value, json};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(90);

/// Builds a [`Client`] for a worker at `url` with `token`, preferring a per-instance `tls_ca_pem` (e.g. GCE
/// native TLS) and otherwise applying `FOLO_TLS_CA` only for `https://` remote workers.
pub(crate) fn client(
    url: &str,
    token: &str,
    use_tls_ca: bool,
    tls_ca_pem: Option<&str>,
) -> Result<Client, String> {
    client_with_ca_var(
        url,
        token,
        use_tls_ca,
        tls_ca_pem,
        std::env::var_os(folo_cloud::TLS_CA_ENV).as_deref(),
    )
}

fn client_with_ca_var(
    url: &str,
    token: &str,
    use_tls_ca: bool,
    tls_ca_pem: Option<&str>,
    raw_ca: Option<&std::ffi::OsStr>,
) -> Result<Client, String> {
    let is_https = url.get(..8).is_some_and(|s| s.eq_ignore_ascii_case("https://"));
    if is_https && let Some(pem) = tls_ca_pem.filter(|p| !p.trim().is_empty()) {
        return Client::with_tls_ca_pem(url, CONNECT_TIMEOUT, REQUEST_TIMEOUT, pem.as_bytes())
            .map(|c| c.token(token));
    }
    let tls_ca = if use_tls_ca && is_https {
        folo_cloud::tls_ca_from_os(raw_ca).map_err(|e| e.message)?
    } else {
        None
    };
    let client = match tls_ca.as_ref() {
        Some(ca) => Client::with_tls_ca(url, CONNECT_TIMEOUT, REQUEST_TIMEOUT, ca),
        None => Client::with_timeouts(url, CONNECT_TIMEOUT, REQUEST_TIMEOUT),
    };
    Ok(client.token(token))
}

/// Verifies required worker features, optional `folo2_arch` support (when `folo2`), GPU availability (when
/// `gpu`), and AMP support (when `amp`).
pub(crate) fn check(
    system: &SystemResponse,
    version: &str,
    gpu: bool,
    amp: bool,
    folo2: bool,
    schedule_overrides: bool,
) -> Result<(), String> {
    let missing: Vec<&str> = folo_cloud::remote::REQUIRED_FEATURES
        .into_iter()
        .filter(|f| !system.features.iter().any(|g| g == f))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "the worker runs FOLO {version}, which cannot train cloud runs (it lacks {}); it needs FOLO {} or later",
            missing.join(", "),
            env!("CARGO_PKG_VERSION")
        ));
    }
    if folo2 && !system.features.iter().any(|f| f == crate::store::FEATURE_FOLO2_ARCH) {
        return Err(format!(
            "the worker runs FOLO {version}, which does not support folo2 architectures (it lacks {}); \
             it needs FOLO {} or later, or select a folo-n..folo-x architecture",
            crate::store::FEATURE_FOLO2_ARCH,
            env!("CARGO_PKG_VERSION")
        ));
    }
    if schedule_overrides
        && !system.features.iter().any(|f| f == crate::store::FEATURE_TRAIN_SCHEDULE_OVERRIDES)
    {
        return Err(format!(
            "the worker runs FOLO {version}, which does not support schedule overrides (`cos_lr`, `patience`, \
             `lrf`, `warmup_epochs`; it lacks {}); upgrade the worker to FOLO {} or later, or omit those fields",
            crate::store::FEATURE_TRAIN_SCHEDULE_OVERRIDES,
            env!("CARGO_PKG_VERSION")
        ));
    }
    let device = system.capabilities.as_ref().map_or("cpu", |c| c.device.as_str());
    if gpu && !device.starts_with("gpu") {
        let adapters: Vec<String> = system
            .system
            .gpus
            .iter()
            .map(|g| format!("{} ({:?})", g.name, g.backend).to_lowercase())
            .collect();
        let reported = if adapters.is_empty() {
            "it reported no GPU adapter".into()
        } else {
            format!("the adapters it reported: {}", adapters.join(", "))
        };
        return Err(format!(
            "the instance has no GPU FOLO can use, so it would train on the CPU at GPU prices ({reported}); the \
             provider's image may lack the Vulkan driver"
        ));
    }
    if amp && let Some(c) = system.capabilities.as_ref().filter(|c| !c.amp.available) {
        return Err(format!(
            "the run uses mixed precision (amp), which the worker cannot train: {}",
            c.amp.reason.as_deref().unwrap_or("not available")
        ));
    }
    Ok(())
}

/// Orders polled steps and epochs in trainer emission order (each epoch's steps, then the epoch).
pub(crate) fn in_order(m: RunMetrics) -> Vec<RunEvent> {
    let mut events: Vec<(u32, u8, u64, RunEvent)> = m
        .steps
        .into_iter()
        .map(|s| (s.epoch, 0, s.step, RunEvent::Step(s)))
        .chain(m.epochs.into_iter().map(|e| (e.epoch, 1, 0, RunEvent::Epoch(e))))
        .collect();
    events.sort_by_key(|e| (e.0, e.1, e.2));
    events.into_iter().map(|e| e.3).collect()
}

/// Converts worker `/samples` JSON into the local `samples/epoch_NNN.json` format.
pub(crate) fn samples_file(s: &RunSamples, classes: &[String], val_offset: u64) -> Value {
    let samples: Vec<Value> = s
        .samples
        .iter()
        .map(|x| {
            let index = x.image_id.parse::<u64>().unwrap_or(0).saturating_sub(val_offset);
            let pred: Vec<Value> = x
                .pred
                .iter()
                .map(|b| json!({ "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "class": b.class, "score": b.score }))
                .collect();
            json!({ "index": index, "file": null, "width": x.width, "height": x.height, "truth": x.truth, "pred": pred })
        })
        .collect();
    json!({ "epoch": s.epoch, "classes": classes, "samples": samples })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn system(features: &[&str], device: &str, amp: bool) -> SystemResponse {
        serde_json::from_value(json!({
            "cpu": { "name": "c", "threads": 1, "util": 0.0 },
            "memory": { "used_bytes": 0, "total_bytes": 0 },
            "gpus": [{ "ordinal": 0, "name": "llvmpipe", "backend": "vulkan", "memory_bytes": 0 }],
            "features": features,
            "capabilities": {
                "device": device,
                "shader_f16": false,
                "tensor_cores": { "available": false, "enabled": false },
                "amp": { "available": amp, "reason": (!amp).then_some("no tensor cores") }
            }
        }))
        .unwrap()
    }

    #[test]
    fn the_worker_check_names_what_failed() {
        let all = ["uploads", "run_cursors", "run_checkpoint"];
        let with_v2 = ["uploads", "run_cursors", "run_checkpoint", crate::store::FEATURE_FOLO2_ARCH];
        let with_sched =
            ["uploads", "run_cursors", "run_checkpoint", crate::store::FEATURE_TRAIN_SCHEDULE_OVERRIDES];
        assert_eq!(check(&system(&all, "gpu:0", true), "0.1.0", true, true, false, false), Ok(()));
        assert_eq!(check(&system(&with_v2, "gpu:0", true), "0.1.0", true, true, true, false), Ok(()));
        assert_eq!(check(&system(&with_sched, "gpu:0", true), "0.1.0", true, true, false, true), Ok(()));
        let no_v2 = check(&system(&all, "gpu:0", true), "0.1.0", true, false, true, false).unwrap_err();
        assert!(no_v2.contains("folo2") && no_v2.contains(crate::store::FEATURE_FOLO2_ARCH), "{no_v2}");
        let no_sched = check(&system(&all, "gpu:0", true), "0.1.0", true, false, false, true).unwrap_err();
        assert!(no_sched.contains(crate::store::FEATURE_TRAIN_SCHEDULE_OVERRIDES), "{no_sched}");
        let old =
            check(&system(&["uploads"], "gpu:0", true), "0.0.9", true, false, false, false).unwrap_err();
        assert!(old.contains("FOLO 0.0.9") && old.contains("run_cursors, run_checkpoint"));
        let cpu = check(&system(&all, "cpu", false), "0.1.0", true, false, false, false).unwrap_err();
        assert!(cpu.contains("no GPU") && cpu.contains("llvmpipe (vulkan)"));
        assert_eq!(check(&system(&all, "cpu", false), "0.1.0", false, false, false, false), Ok(()));
        let amp = check(&system(&all, "gpu:0", false), "0.1.0", true, true, false, false).unwrap_err();
        assert!(amp.contains("mixed precision") && amp.contains("no tensor cores"));
    }

    #[test]
    fn worker_client_applies_tls_ca_only_to_https_remote_workers() {
        use std::ffi::OsStr;
        let dir = folo_test_support::TestDir::new("worker-client-tls-ca");
        let (missing, bad) = (dir.join("missing-ca.pem"), dir.join("bad-ca.pem"));
        std::fs::write(&bad, "not valid pem").unwrap();
        for (url, tls, ca) in [
            ("https://pod-7878.proxy.runpod.net", false, Some(missing.as_os_str())),
            ("https://pod-7878.proxy.runpod.net", false, Some(bad.as_os_str())),
            ("http://127.0.0.1:7878", true, Some(missing.as_os_str())),
            ("https://127.0.0.1:7878", true, None),
            ("https://127.0.0.1:7878", true, Some(OsStr::new(""))),
        ] {
            assert!(client_with_ca_var(url, "tok", tls, None, ca).is_ok(), "{url}");
        }
        for (url, ca) in
            [("HTTPS://127.0.0.1:7878", missing.as_os_str()), ("https://127.0.0.1:7878", bad.as_os_str())]
        {
            assert!(
                client_with_ca_var(url, "tok", true, None, Some(ca))
                    .unwrap_err()
                    .contains(folo_cloud::TLS_CA_ENV)
            );
        }
        assert!(client_with_ca_var("https://127.0.0.1:7878", "tok", false, Some("not pem"), None).is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn per_instance_tls_ca_verifies_ip_leaf_and_persists_across_restart() {
        use crate::cloud::state::Private;
        use crate::mock::MockStore;

        // Mirrors GCE bootstrap_script: ephemeral CA (CA:TRUE) signing an IP-SAN leaf cert (CA:FALSE).
        let ca_key = rcgen::KeyPair::generate().unwrap();
        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        ca_params.key_usages = vec![rcgen::KeyUsagePurpose::KeyCertSign, rcgen::KeyUsagePurpose::CrlSign];
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();
        let ca_pem = ca_cert.pem();
        let ca_issuer = rcgen::Issuer::new(ca_params, ca_key);

        let leaf_key = rcgen::KeyPair::generate().unwrap();
        let mut leaf_params = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()]).unwrap();
        leaf_params.is_ca = rcgen::IsCa::NoCa;
        leaf_params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
        leaf_params.extended_key_usages = vec![rcgen::ExtendedKeyUsagePurpose::ServerAuth];
        let leaf_cert = leaf_params.signed_by(&leaf_key, &ca_issuer).unwrap();

        let dir = folo_test_support::TestDir::new("worker-per-instance-tls");
        let (cert_path, key_path) = (dir.join("cert.pem"), dir.join("key.pem"));
        std::fs::write(&cert_path, leaf_cert.pem()).unwrap();
        std::fs::write(&key_path, leaf_key.serialize_pem()).unwrap();

        let token = "gce-worker-token-0123456789";
        let tls = crate::TlsConfig::from_pem_files(&cert_path, &key_path).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("https://{addr}");
        assert!(url.starts_with("https://127.0.0.1:"));

        let server = crate::Server::new(
            std::sync::Arc::new(MockStore::new()),
            crate::Options { token: crate::Token::new(token), bind: Some(addr.ip()), ..Default::default() },
        );
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let serve_task = tokio::spawn(async move {
            server
                .serve_tls(listener, tls, async move {
                    let _ = stop_rx.await;
                })
                .await
        });

        // Persist and reload `runs/<id>/cloud.json` to simulate a control-plane restart.
        let saved = Private {
            worker_url: Some(url.clone()),
            tls_ca_pem: Some(ca_pem),
            token: Some(token.into()),
            ..Default::default()
        };
        saved.save(&dir);
        let reloaded = Private::load(&dir);
        assert_eq!(reloaded.tls_ca_pem.as_deref(), saved.tls_ca_pem.as_deref());

        let reloaded_url = reloaded.worker_url.unwrap();
        let reloaded_tok = reloaded.token.unwrap();
        let reloaded_ca = reloaded.tls_ca_pem.unwrap();
        let health: folo_api::Health = tokio::task::spawn_blocking(move || {
            let c = client(&reloaded_url, &reloaded_tok, false, Some(&reloaded_ca)).unwrap();
            c.get("/health").unwrap()
        })
        .await
        .unwrap();
        assert_eq!(health.status, "ok");

        // Without the per-instance CA, the default roots must reject the ephemeral cert.
        let untrusted_url = url.clone();
        let rejected = tokio::task::spawn_blocking(move || {
            let c = client(&untrusted_url, token, false, None).unwrap();
            c.get::<folo_api::Health>("/health").is_err()
        })
        .await
        .unwrap();
        assert!(rejected);

        let _ = stop_tx.send(());
        serve_task.await.unwrap().unwrap();
    }
}
