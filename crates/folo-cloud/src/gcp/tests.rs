use super::*;
use crate::fixture::{Answer, Fixture, assert_error, bash_syntax, values as kv};
use crate::{ErrorKind, InstanceState, LaunchSpec, Provider};

const REFRESH: &str = "1//0g_GCP_REFRESH_SECRET_1234";
const CLIENT_SECRET: &str = "GOCSPX-GCP_CLIENT_SECRET_5678";
const WORKER_TOKEN: &str = "wrk_gcp_secret_token_99999999";

fn adc_values(project: &str, zone: Option<&str>) -> crate::Values {
    let creds = format!(
        r#"{{"type":"authorized_user","client_id":"cid","client_secret":"{CLIENT_SECRET}","refresh_token":"{REFRESH}"}}"#
    );
    let mut pairs = vec![(PROJECT_FIELD, project), ("credentials_key", &creds)];
    if let Some(z) = zone {
        pairs.push((ZONE_FIELD, z));
    }
    kv(&pairs)
}

fn oauth_ok() -> Answer {
    Answer::json(200, r#"{"access_token":"ya29.gcp_access_token_1","expires_in":3600}"#)
}

#[test]
fn info_and_name_sanitization() {
    let info = Gcp::new().info();
    assert_eq!((info.id.as_str(), info.provisions, info.self_terminates), ("gcp", true, true));
    assert_eq!(gce_name("folo-run_Ab12-dead"), "folo-run-ab12-dead");
    assert_eq!(gce_name("123_abc_"), "f123-abc");
}

#[test]
fn check_verifies_zone_and_notes_static_token() {
    let f = Fixture::serve(vec![oauth_ok(), Answer::json(200, r#"{"name":"us-central1-a"}"#)]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let acc = gcp.check(&adc_values("my-proj", None)).unwrap();
    assert_eq!(acc.label.as_deref(), Some("my-proj (us-central1-a)"));
    assert_eq!(acc.note, None);
    let reqs = f.requests();
    assert_eq!(reqs[1].path, "/projects/my-proj/zones/us-central1-a");
    assert_eq!(reqs[1].header("authorization"), Some("Bearer ya29.gcp_access_token_1"));

    let f2 = Fixture::serve(vec![Answer::json(200, r#"{"name":"europe-west4-a"}"#)]);
    let gcp2 = Gcp::with_urls(f2.base(), f2.url("/token"));
    let acc2 = gcp2
        .check(&kv(&[
            (PROJECT_FIELD, "my-proj"),
            (ZONE_FIELD, "europe-west4-a"),
            ("credentials_key", "ya29.direct_token_123456"),
        ]))
        .unwrap();
    assert!(acc2.note.as_deref().is_some_and(|n| n.contains("static OAuth2 access token")));
}

#[test]
fn offers_filters_supported_gpus_and_sorts_cheapest_first() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"items":[
                {"name":"nvidia-tesla-t4"},
                {"name":"nvidia-l4"},
                {"name":"nvidia-a100-80gb"},
                {"name":"nvidia-h100-80gb"},
                {"name":"nvidia-unknown-gpu"},
                {"name":"nvidia-tesla-v100","deprecated":{"state":"DEPRECATED"}}
            ]}"#,
        ),
    ]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let offers = gcp.offers(&adc_values("my-proj", Some("us-central1-a"))).unwrap();
    let ids: Vec<&str> = offers.iter().map(|o| o.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "nvidia-tesla-t4@spot",
            "nvidia-l4@spot",
            "nvidia-tesla-t4@standard",
            "nvidia-l4@standard",
            "nvidia-a100-80gb@spot",
            "nvidia-h100-80gb@spot",
            "nvidia-a100-80gb@standard",
        ]
    );
    assert!(offers.iter().all(|o| o.region.as_deref() == Some("us-central1-a")));
    // H100 Standard (a3-highgpu-1g) is suppressed in both offers and launch validation.
    let err = gcp
        .launch(
            &adc_values("my-proj", None),
            &LaunchSpec {
                name: "folo-h100".into(),
                offer_id: "nvidia-h100-80gb@standard".into(),
                disk_gb: 50,
                token: WORKER_TOKEN.into(),
                lifetime_s: 3600,
                worker_base_url: "https://example.com/folo".into(),
            },
        )
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::NoOffer);
}

#[test]
fn launch_polls_ops_uses_max_run_duration_without_sa_and_finds_stopped_vms() {
    let cert_pem = "-----BEGIN CERTIFICATE-----\nFAKECERT\n-----END CERTIFICATE-----\n";
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::empty(404), // GET firewall -> missing
        Answer::json(200, r#"{"name":"op-fw","status":"RUNNING"}"#), // POST firewall -> async op
        Answer::json(200, r#"{"name":"op-fw","status":"DONE"}"#), // GET global op -> DONE
        Answer::json(200, r#"{"name":"op-vm","status":"RUNNING"}"#), // POST instances -> async op
        Answer::json(200, r#"{"name":"op-vm","status":"DONE"}"#), // GET zonal op -> DONE
        Answer::json(200, r#"{"name":"folo-run-1-ab","status":"STAGING"}"#), // state 1: starting
        Answer::json(
            200,
            r#"{"name":"folo-run-1-ab","status":"RUNNING","networkInterfaces":[{"accessConfigs":[{"natIP":"34.1.2.3"}]}]}"#,
        ),
        Answer::empty(404), // guest attrs not yet published
        Answer::json(
            200,
            r#"{"name":"folo-run-1-ab","status":"RUNNING","networkInterfaces":[{"accessConfigs":[{"natIP":"34.1.2.3"}]}]}"#,
        ),
        Answer::json(
            200,
            serde_json::json!({"queryValue":{"items":[{"key": GUEST_ATTR_CERT_KEY, "value": cert_pem}]}})
                .to_string(),
        ),
        // find returns BOTH running and TERMINATED VMs so stopped VMs still get deleted.
        Answer::json(
            200,
            r#"{"items":[{"name":"folo-run-1-ab","status":"RUNNING"},{"name":"folo-stopped","status":"TERMINATED"}]}"#,
        ),
        Answer::json(200, r#"{"name":"op-del","status":"RUNNING"}"#), // DELETE -> async op
        Answer::json(200, r#"{"name":"op-del","status":"DONE"}"#),    // GET zonal delete op -> DONE
    ]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let v = adc_values("my-proj", None);
    let spec = LaunchSpec {
        name: "folo-run_1-ab".into(),
        offer_id: "nvidia-l4@spot".into(),
        disk_gb: 30,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let vm = gcp.launch(&v, &spec).unwrap();
    assert_eq!(vm, "folo-run-1-ab");
    assert_eq!(gcp.state(&v, &vm).unwrap(), InstanceState::Starting);
    assert_eq!(gcp.state(&v, &vm).unwrap(), InstanceState::Starting);
    assert_eq!(
        gcp.state(&v, &vm).unwrap(),
        InstanceState::Running { url: "https://34.1.2.3:7878".into(), tls_ca_pem: Some(cert_pem.into()) }
    );
    assert_eq!(gcp.find(&v, "folo-run_1-ab").unwrap(), vec!["folo-run-1-ab", "folo-stopped"]);
    gcp.terminate(&v, &vm).unwrap();

    let reqs = f.requests();
    let create_req = reqs.iter().find(|r| r.method == "POST" && r.path.ends_with("/instances")).unwrap();
    let body = create_req.json();
    assert_eq!(body["machineType"], "zones/us-central1-a/machineTypes/g2-standard-4");
    assert_eq!(body["disks"][0]["initializeParams"]["sourceImage"], IMAGE_G2);
    assert!(body.get("guestAccelerators").is_none(), "G2 embeds L4 natively");
    assert!(body.get("serviceAccounts").is_none(), "no default service account attached");
    assert_eq!(body["scheduling"]["provisioningModel"], "SPOT");
    assert_eq!(body["scheduling"]["instanceTerminationAction"], "DELETE");
    assert_eq!(body["scheduling"]["maxRunDuration"]["seconds"], "4200");
    assert_eq!(body["disks"][0]["initializeParams"]["diskSizeGb"], "50");
}

#[test]
fn guest_failed_attribute_reports_stopped_and_op_poll_429_stays_unavailable() {
    let cert_pem = "-----BEGIN CERTIFICATE-----\nFAKECERT\n-----END CERTIFICATE-----\n";
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"name":"folo-run-3-ef","status":"RUNNING","networkInterfaces":[{"accessConfigs":[{"natIP":"34.1.2.3"}]}]}"#,
        ),
        Answer::json(
            200,
            serde_json::json!({
                "queryValue": {
                    "items": [
                        {"key": GUEST_ATTR_CERT_KEY, "value": cert_pem},
                        {"key": GUEST_ATTR_FAILED_KEY, "value": "1"}
                    ]
                }
            })
            .to_string(),
        ),
        // Firewall creation failure propagates when firewall does not exist afterwards.
        Answer::empty(404), // GET firewall -> missing
        Answer::json(200, r#"{"name":"op-fw-bad","status":"RUNNING"}"#),
        Answer::json(
            200,
            r#"{"name":"op-fw-bad","status":"DONE","error":{"errors":[{"code":"CONDITION_NOT_MET","message":"fw denied"}]}}"#,
        ),
        Answer::empty(404), // re-check GET firewall -> still missing
        // Accepted VM create whose operation poll hits sustained 429 stays Unavailable so reaper stays armed.
        Answer::json(200, r#"{"name":"folo-worker-allow-7878"}"#), // GET firewall -> exists
        Answer::json(200, r#"{"name":"op-vm-429","status":"RUNNING"}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
    ]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let v = adc_values("my-proj", None);
    assert_eq!(gcp.state(&v, "folo-run-3-ef").unwrap(), InstanceState::Stopped);

    let spec = LaunchSpec {
        name: "folo-run_3-ef".into(),
        offer_id: "nvidia-tesla-t4@spot".into(),
        disk_gb: 50,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let fw_err = gcp.launch(&v, &spec).unwrap_err();
    assert_error(&fw_err, ErrorKind::Refused, "fw denied", &[REFRESH, WORKER_TOKEN]);

    let poll_err = gcp.launch(&v, &spec).unwrap_err();
    assert_eq!(poll_err.kind, ErrorKind::Unavailable);
}

#[test]
fn guest_attributes_reads_are_paced_under_rate_limit() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"name":"folo-run-paced","status":"RUNNING","networkInterfaces":[{"accessConfigs":[{"natIP":"34.1.2.3"}]}]}"#,
        ),
        Answer::empty(404), // 1st getGuestAttributes
        Answer::json(
            200,
            r#"{"name":"folo-run-paced","status":"RUNNING","networkInterfaces":[{"accessConfigs":[{"natIP":"34.1.2.3"}]}]}"#,
        ),
        // No second getGuestAttributes answer provided: the second state() must reuse the cached Starting state.
    ]);
    let mut gcp = Gcp::with_urls(f.base(), f.url("/token"));
    gcp.guest_attr_interval = Duration::from_secs(7);
    let v = adc_values("my-proj", None);
    assert_eq!(gcp.state(&v, "folo-run-paced").unwrap(), InstanceState::Starting);
    assert_eq!(gcp.state(&v, "folo-run-paced").unwrap(), InstanceState::Starting);
    let ga_reqs = f.requests().into_iter().filter(|r| r.path.contains("getGuestAttributes")).count();
    assert_eq!(ga_reqs, 1, "expected Guest Attributes read to be paced across back-to-back state() polls");
}

#[test]
fn async_operation_failures_map_capacity_and_keep_failed_deletes_retryable() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"folo-worker-allow-7878"}"#), // firewall exists
        Answer::json(200, r#"{"name":"op-ins","status":"RUNNING"}"#),
        Answer::json(
            200,
            r#"{"name":"op-ins","status":"DONE","error":{"errors":[{"code":"ZONE_RESOURCE_POOL_EXHAUSTED","message":"no L4 in zone for ya29.gcp_access_token_1"}]}}"#,
        ),
        Answer::json(200, r#"{"name":"op-del","status":"RUNNING"}"#),
        Answer::json(
            200,
            r#"{"name":"op-del","status":"DONE","error":{"errors":[{"code":"BACKEND_ERROR","message":"delete failed"}]}}"#,
        ),
    ]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let v = adc_values("my-proj", None);
    let spec = LaunchSpec {
        name: "folo-run_2-cd".into(),
        offer_id: "nvidia-l4@standard".into(),
        disk_gb: 50,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let ins_err = gcp.launch(&v, &spec).unwrap_err();
    assert_error(
        &ins_err,
        ErrorKind::Refused,
        "ZONE_RESOURCE_POOL_EXHAUSTED",
        &["ya29.gcp_access_token_1", REFRESH, WORKER_TOKEN],
    );
    let del_err = gcp.terminate(&v, "folo-run-2-cd").unwrap_err();
    assert_error(&del_err, ErrorKind::Unavailable, "delete failed", &[REFRESH]);
}

#[test]
fn failure_scrubs_secrets_and_startup_script_parses_with_bash() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            403,
            format!(
                r#"{{"error":{{"status":"PERMISSION_DENIED","message":"quota exceeded for {REFRESH}"}}}}"#
            ),
        ),
    ]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let err = gcp.check(&adc_values("my-proj", None)).unwrap_err();
    assert_error(&err, ErrorKind::Refused, "quota exceeded", &[REFRESH, CLIENT_SECRET]);

    let script = bootstrap_script("https://example.com/it's", 7878, 3600).unwrap();
    assert!(script.contains("basicConstraints=critical,CA:TRUE"));
    assert!(script.contains("basicConstraints=critical,CA:FALSE"));
    assert!(script.contains("-days 35"));
    assert!(script.contains("--tls-cert /etc/folo/cert.pem --tls-key /etc/folo/key.pem"));
    assert!(script.contains("linux-modules-nvidia-"));
    assert!(script.contains("guest-attributes/folo/tls-cert"));
    assert!(script.contains("guest-attributes/folo/worker-failed"));
    assert!(
        script.lines().filter(|l| !l.trim_start().starts_with('#')).all(|l| !l.contains("poweroff")),
        "must not invoke poweroff (clears GCE maxRunDuration deletion)"
    );
    assert!(!script.contains(WORKER_TOKEN));
    if let Some(res) = bash_syntax(&script) {
        assert_eq!(res, Ok(()), "{script}");
    }
}
