use super::*;
use crate::fixture::{
    Answer, Fixture, adc_json, assert_error, bash_syntax, launch_spec, oauth_ok as mk_oauth, values as kv,
};
use crate::{ErrorKind, InstanceState, LaunchSpec, Provider};

const REFRESH: &str = "1//0g_GCP_REFRESH_SECRET_1234";
const CLIENT_SECRET: &str = "GOCSPX-GCP_CLIENT_SECRET_5678";
const WORKER_TOKEN: &str = "wrk_gcp_secret_token_99999999";
const CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\nFAKECERT\n-----END CERTIFICATE-----\n";

fn adc_values(project: &str, zone: Option<&str>) -> crate::Values {
    let creds = adc_json("cid", CLIENT_SECRET, REFRESH, "");
    let mut pairs = vec![(PROJECT_FIELD, project), ("credentials_key", &creds)];
    if let Some(z) = zone {
        pairs.push((ZONE_FIELD, z));
    }
    kv(&pairs)
}

fn oauth_ok() -> Answer {
    mk_oauth("ya29.gcp_access_token_1")
}

fn test_spec(name: &str, offer_id: &str, disk_gb: u32) -> LaunchSpec {
    launch_spec(name, offer_id, disk_gb, WORKER_TOKEN, "https://example.com/folo")
}

fn vm_running(name: &str) -> Answer {
    Answer::json(
        200,
        format!(
            r#"{{"name":"{name}","status":"RUNNING","networkInterfaces":[{{"accessConfigs":[{{"natIP":"34.1.2.3"}}]}}]}}"#
        ),
    )
}

#[test]
fn info_check_and_offers_filtering() {
    let info = Gcp::new().info();
    assert_eq!((info.id.as_str(), info.provisions, info.self_terminates), ("gcp", true, true));
    assert_eq!(
        (gce_name("folo-run_Ab12-dead"), gce_name("123_abc_")),
        ("folo-run-ab12-dead".into(), "f123-abc".into())
    );

    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"us-central1-a"}"#),
        Answer::json(
            200,
            r#"{"items":[{"name":"nvidia-tesla-t4"},{"name":"nvidia-l4"},{"name":"nvidia-a100-80gb"},{"name":"nvidia-h100-80gb"},{"name":"nvidia-unknown-gpu"},{"name":"nvidia-tesla-v100","deprecated":{"state":"DEPRECATED"}}]}"#,
        ),
    ]);
    let gcp = Gcp::with_urls(f.base(), f.url("/token"));
    let v = adc_values("my-proj", None);
    let acc = gcp.check(&v).unwrap();
    assert_eq!((acc.label.as_deref(), acc.note), (Some("my-proj (us-central1-a)"), None));
    let offers = gcp.offers(&adc_values("my-proj", Some("us-central1-a"))).unwrap();
    assert_eq!(
        offers.iter().map(|o| o.id.as_str()).collect::<Vec<_>>(),
        [
            "nvidia-tesla-t4@spot",
            "nvidia-l4@spot",
            "nvidia-tesla-t4@standard",
            "nvidia-l4@standard",
            "nvidia-a100-80gb@spot",
            "nvidia-h100-80gb@spot",
            "nvidia-a100-80gb@standard"
        ]
    );
    assert!(offers.iter().all(|o| o.region.as_deref() == Some("us-central1-a")));
    assert_eq!(
        gcp.launch(&v, &test_spec("folo-h100", "nvidia-h100-80gb@standard", 50)).unwrap_err().kind,
        ErrorKind::NoOffer
    );
    let reqs = f.requests();
    assert_eq!(
        (reqs[1].path.as_str(), reqs[1].header("authorization")),
        ("/projects/my-proj/zones/us-central1-a", Some("Bearer ya29.gcp_access_token_1"))
    );

    let f2 = Fixture::serve(vec![Answer::json(200, r#"{"name":"europe-west4-a"}"#)]);
    let acc2 = Gcp::with_urls(f2.base(), f2.url("/token"))
        .check(&kv(&[
            (PROJECT_FIELD, "my-proj"),
            (ZONE_FIELD, "europe-west4-a"),
            ("credentials_key", "ya29.direct_token_123456"),
        ]))
        .unwrap();
    assert!(acc2.note.as_deref().is_some_and(|n| n.contains("static OAuth2 access token")));
}

#[test]
fn launch_state_guest_attrs_find_and_terminate_lifecycle() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::empty(404),
        Answer::json(200, r#"{"name":"op-fw","status":"RUNNING"}"#),
        Answer::json(200, r#"{"name":"op-fw","status":"DONE"}"#),
        Answer::json(200, r#"{"name":"op-vm","status":"RUNNING"}"#),
        Answer::json(200, r#"{"name":"op-vm","status":"DONE"}"#),
        Answer::json(200, r#"{"name":"folo-run-1-ab","status":"STAGING"}"#),
        vm_running("folo-run-1-ab"),
        Answer::empty(404),
        vm_running("folo-run-1-ab"),
        Answer::json(
            200,
            serde_json::json!({"queryValue":{"items":[{"key": GUEST_ATTR_CERT_KEY, "value": CERT_PEM}]}})
                .to_string(),
        ),
        Answer::json(
            200,
            r#"{"items":[{"name":"folo-run-1-ab","status":"RUNNING"},{"name":"folo-stopped","status":"TERMINATED"}]}"#,
        ),
        Answer::json(200, r#"{"name":"op-del","status":"RUNNING"}"#),
        Answer::json(200, r#"{"name":"op-del","status":"DONE"}"#),
    ]);
    let (gcp, v) = (Gcp::with_urls(f.base(), f.url("/token")), adc_values("my-proj", None));
    let vm = gcp.launch(&v, &test_spec("folo-run_1-ab", "nvidia-l4@spot", 30)).unwrap();
    assert_eq!(vm, "folo-run-1-ab");
    assert_eq!(gcp.state(&v, &vm).unwrap(), InstanceState::Starting);
    assert_eq!(gcp.state(&v, &vm).unwrap(), InstanceState::Starting);
    assert_eq!(
        gcp.state(&v, &vm).unwrap(),
        InstanceState::Running { url: "https://34.1.2.3:7878".into(), tls_ca_pem: Some(CERT_PEM.into()) }
    );
    assert_eq!(gcp.find(&v, "folo-run_1-ab").unwrap(), vec!["folo-run-1-ab", "folo-stopped"]);
    gcp.terminate(&v, &vm).unwrap();

    let body = f
        .requests()
        .into_iter()
        .find(|r| r.method == "POST" && r.path.ends_with("/instances"))
        .unwrap()
        .json();
    assert_eq!(body["machineType"], "zones/us-central1-a/machineTypes/g2-standard-4");
    assert_eq!(body["labels"][LABEL_NAME], "folo-run-1-ab");
    assert_eq!(body["disks"][0]["initializeParams"]["sourceImage"], IMAGE_G2);
    assert!(body.get("guestAccelerators").is_none() && body.get("serviceAccounts").is_none());
    assert_eq!(
        (
            &body["scheduling"]["provisioningModel"],
            &body["scheduling"]["instanceTerminationAction"],
            &body["scheduling"]["maxRunDuration"]["seconds"],
            &body["disks"][0]["initializeParams"]["diskSizeGb"]
        ),
        (&"SPOT".into(), &"DELETE".into(), &"4200".into(), &"50".into())
    );

    // Guest Attributes reads are paced under the 10 QPM limit.
    let f2 = Fixture::serve(vec![
        oauth_ok(),
        vm_running("folo-run-paced"),
        Answer::empty(404),
        vm_running("folo-run-paced"),
    ]);
    let mut gcp2 = Gcp::with_urls(f2.base(), f2.url("/token"));
    gcp2.guest_attr_interval = Duration::from_secs(7);
    assert_eq!(
        (gcp2.state(&v, "folo-run-paced").unwrap(), gcp2.state(&v, "folo-run-paced").unwrap()),
        (InstanceState::Starting, InstanceState::Starting)
    );
    assert_eq!(f2.requests().into_iter().filter(|r| r.path.contains("getGuestAttributes")).count(), 1);
}

#[test]
fn failure_mapping_secret_scrubbing_and_startup_script() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        vm_running("folo-run-3-ef"),
        Answer::json(200, serde_json::json!({"queryValue":{"items":[{"key": GUEST_ATTR_CERT_KEY, "value": CERT_PEM},{"key": GUEST_ATTR_FAILED_KEY, "value": "1"}]}}).to_string()),
        Answer::empty(404),
        Answer::json(200, r#"{"name":"op-fw-bad","status":"RUNNING"}"#),
        Answer::json(200, r#"{"name":"op-fw-bad","status":"DONE","error":{"errors":[{"code":"CONDITION_NOT_MET","message":"fw denied"}]}}"#),
        Answer::empty(404),
        Answer::json(200, r#"{"name":"folo-worker-allow-7878"}"#),
        Answer::json(200, r#"{"name":"op-vm-429","status":"RUNNING"}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(200, r#"{"name":"folo-worker-allow-7878"}"#),
        Answer::json(200, r#"{"name":"op-ins","status":"RUNNING"}"#),
        Answer::json(200, r#"{"name":"op-ins","status":"DONE","error":{"errors":[{"code":"ZONE_RESOURCE_POOL_EXHAUSTED","message":"no L4 in zone for ya29.gcp_access_token_1"}]}}"#),
        Answer::json(200, r#"{"name":"op-del","status":"RUNNING"}"#),
        Answer::json(200, r#"{"name":"op-del","status":"DONE","error":{"errors":[{"code":"BACKEND_ERROR","message":"delete failed"}]}}"#),
        Answer::json(403, format!(r#"{{"error":{{"status":"PERMISSION_DENIED","message":"quota exceeded for {REFRESH}"}}}}"#)),
    ]);
    let (gcp, v) = (Gcp::with_urls(f.base(), f.url("/token")), adc_values("my-proj", None));
    assert_eq!(gcp.state(&v, "folo-run-3-ef").unwrap(), InstanceState::Stopped);
    let t4 = test_spec("folo-run_3-ef", "nvidia-tesla-t4@spot", 50);
    assert_error(
        &gcp.launch(&v, &t4).unwrap_err(),
        ErrorKind::Refused,
        "fw denied",
        &[REFRESH, WORKER_TOKEN],
    );
    assert_eq!(gcp.launch(&v, &t4).unwrap_err().kind, ErrorKind::Unavailable);
    let t4_body = f
        .requests()
        .into_iter()
        .find(|r| r.method == "POST" && r.path.ends_with("/instances"))
        .unwrap()
        .json();
    assert_eq!(
        (
            &t4_body["guestAccelerators"][0]["acceleratorType"],
            &t4_body["guestAccelerators"][0]["acceleratorCount"],
            &t4_body["labels"][LABEL_NAME]
        ),
        (&"zones/us-central1-a/acceleratorTypes/nvidia-tesla-t4".into(), &1.into(), &"folo-run-3-ef".into())
    );
    assert!(
        t4_body["metadata"]["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|it| it["key"] == "folo-token" && it["value"] == WORKER_TOKEN)
    );
    assert_error(
        &gcp.launch(&v, &test_spec("folo-run_2-cd", "nvidia-l4@standard", 50)).unwrap_err(),
        ErrorKind::Refused,
        "ZONE_RESOURCE_POOL_EXHAUSTED",
        &["ya29.gcp_access_token_1", REFRESH, WORKER_TOKEN],
    );
    assert_error(
        &gcp.terminate(&v, "folo-run-2-cd").unwrap_err(),
        ErrorKind::Unavailable,
        "delete failed",
        &[REFRESH],
    );
    assert_error(
        &gcp.check(&v).unwrap_err(),
        ErrorKind::Refused,
        "quota exceeded",
        &[REFRESH, CLIENT_SECRET],
    );

    let script = bootstrap_script("https://example.com/it's", 7878, 3600).unwrap();
    for needle in [
        "basicConstraints=critical,CA:TRUE",
        "basicConstraints=critical,CA:FALSE",
        "-days 35",
        "--tls-cert /etc/folo/cert.pem --tls-key /etc/folo/key.pem",
        "linux-modules-nvidia-",
        "guest-attributes/folo/tls-cert",
        "guest-attributes/folo/worker-failed",
    ] {
        assert!(script.contains(needle), "missing {needle}");
    }
    assert!(script.lines().filter(|l| !l.trim_start().starts_with('#')).all(|l| !l.contains("poweroff")));
    assert!(!script.contains(WORKER_TOKEN));
    if let Some(res) = bash_syntax(&script) {
        assert_eq!(res, Ok(()), "{script}");
    }
}

#[test]
fn blackwell_catalog_parse_offer_and_launch_payload() {
    const GIB: u64 = 1 << 30;
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"items":[{"name":"nvidia-l4"},{"name":"nvidia-rtx-pro-6000"},{"name":"nvidia-h100-80gb"},{"name":"nvidia-b200"}]}"#,
        ),
        Answer::json(200, r#"{"name":"folo-worker-allow-7878"}"#),
        Answer::json(200, r#"{"name":"op-g4","status":"DONE"}"#),
    ]);
    let (gcp, v) = (Gcp::with_urls(f.base(), f.url("/token")), adc_values("my-proj", Some("us-central1-a")));
    let offers = gcp.offers(&v).unwrap();
    let summary: Vec<(&str, &str, u64, &str)> = offers
        .iter()
        .map(|o| (o.id.as_str(), o.gpu.as_str(), o.vram_bytes, o.detail.as_deref().unwrap_or("")))
        .collect();
    // `nvidia-b200` is omitted because Compute Engine's A4 series only ships as an 8-GPU host (`a4-highgpu-8g`).
    assert_eq!(
        summary,
        [
            ("nvidia-l4@spot", "L4", 24 * GIB, "Spot (preemptible) · g2-standard-4"),
            ("nvidia-l4@standard", "L4", 24 * GIB, "Standard · g2-standard-4"),
            (
                "nvidia-rtx-pro-6000@spot",
                "RTX PRO 6000 Blackwell",
                96 * GIB,
                "Spot (preemptible) · g4-standard-48"
            ),
            ("nvidia-h100-80gb@spot", "H100 80GB", 80 * GIB, "Spot (preemptible) · a3-highgpu-1g"),
            ("nvidia-rtx-pro-6000@standard", "RTX PRO 6000 Blackwell", 96 * GIB, "Standard · g4-standard-48"),
        ]
    );

    let (g4_spot, tier) = offers::parse_offer("nvidia-rtx-pro-6000@spot").unwrap();
    assert_eq!(
        (
            g4_spot.machine_type,
            g4_spot.attach_accelerator,
            g4_spot.default_image,
            g4_spot.boot_disk_type,
            g4_spot.nic_type,
            tier
        ),
        ("g4-standard-48", false, IMAGE_G2, "hyperdisk-balanced", Some("GVNIC"), offers::Tier::Spot)
    );
    let (g4_std, tier) = offers::parse_offer("nvidia-rtx-pro-6000@standard").unwrap();
    assert_eq!((g4_std.machine_type, tier), ("g4-standard-48", offers::Tier::Standard));
    assert!(offers::parse_offer("nvidia-b200@spot").is_none());
    assert!(offers::parse_offer("nvidia-b200@standard").is_none());
    assert_eq!(
        gcp.launch(&v, &test_spec("folo-b200", "nvidia-b200@spot", 50)).unwrap_err().kind,
        ErrorKind::NoOffer
    );

    assert_eq!(gcp.launch(&v, &test_spec("folo-g4-1", "nvidia-rtx-pro-6000@spot", 60)).unwrap(), "folo-g4-1");
    let bodies: Vec<_> = f
        .requests()
        .into_iter()
        .filter(|r| r.method == "POST" && r.path.ends_with("/instances"))
        .map(|r| r.json())
        .collect();
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0]["machineType"], "zones/us-central1-a/machineTypes/g4-standard-48");
    assert_eq!(bodies[0]["disks"][0]["initializeParams"]["sourceImage"], IMAGE_G2);
    assert_eq!(
        bodies[0]["disks"][0]["initializeParams"]["diskType"],
        "zones/us-central1-a/diskTypes/hyperdisk-balanced"
    );
    assert_eq!(bodies[0]["networkInterfaces"][0]["nicType"], "GVNIC");
    assert!(bodies[0].get("guestAccelerators").is_none());
}

#[test]
fn malformed_responses_and_duplicate_tls_cert_guest_attributes() {
    // Missing `name` on GCE instances must fail deserialization as Unavailable in both state() and find().
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"status":"TERMINATED"}"#),
        Answer::json(200, r#"{"items":[{"status":"RUNNING"}]}"#),
        vm_running("folo-run-dup"),
        Answer::json(
            200,
            serde_json::json!({
                "queryValue": {
                    "items": [
                        { "key": GUEST_ATTR_CERT_KEY, "value": "" },
                        { "key": GUEST_ATTR_CERT_KEY, "value": CERT_PEM }
                    ]
                }
            })
            .to_string(),
        ),
    ]);
    let (gcp, v) = (Gcp::with_urls(f.base(), f.url("/token")), adc_values("my-proj", None));
    assert_eq!(gcp.state(&v, "folo-run-missing-name").unwrap_err().kind, ErrorKind::Unavailable);
    assert_eq!(gcp.find(&v, "folo-run-missing-name").unwrap_err().kind, ErrorKind::Unavailable);
    // An empty first `tls-cert` entry keeps the VM Starting even if a later duplicate carries a PEM cert.
    assert_eq!(gcp.state(&v, "folo-run-dup").unwrap(), InstanceState::Starting);
    // Truncated positional JSON arrays must not silently default trailing Option fields.
    assert!(serde_json::from_str::<GceOperation>(r#"["op-1","DONE"]"#).is_err());
}
