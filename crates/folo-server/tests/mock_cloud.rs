//! The mock's cloud (docs/API.md, Mock mode -> Cloud) over HTTP: providers, demo connection and offers,
//! connecting (secrets with `bad` rejected), seeded cloud run `run_3c01`, a new cloud run through its phases with
//! instance termination, and `FOLO_MOCK_CLOUD`'s `none` and `off`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Http, wait_async};
use folo_server::api::*;
use folo_server::mock::{MockCloud, PHASE_S};
use folo_server::{MockStore, Store};
use serde_json::{Value, json};

fn mock(cloud: MockCloud) -> (Arc<MockStore>, Http) {
    let store = Arc::new(MockStore::with_cloud(cloud));
    (store.clone(), Http::from_store(store))
}

#[tokio::test]
async fn the_mock_cloud_has_a_connection_offers_and_a_finished_cloud_run() {
    let (_, app) = mock(MockCloud::On);
    let system: Value = app.get("/api/system").await;
    assert!(system["features"].as_array().unwrap().iter().any(|f| f == "cloud"));
    let p: Value = app.get("/api/cloud/providers").await;
    let ids: Vec<&str> =
        p["providers"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["runpod", "remote"]);

    let list: Value = app.get("/api/cloud/connections").await;
    let c = &list["connections"][0];
    assert_eq!(
        (c["id"].as_str(), c["account"].as_str(), c["balance_usd"].as_f64()),
        (Some("cc_4d2a"), Some("you@example.com"), Some(42.17))
    );
    let offers_v: Value = app.get("/api/cloud/connections/cc_4d2a/offers").await;
    let offers = offers_v["offers"].as_array().unwrap();
    assert_eq!(offers.iter().filter(|o| o["availability"] == "none").count(), 1);
    let prices: Vec<f64> = offers.iter().map(|o| o["price_per_hour"].as_f64().unwrap()).collect();
    assert!(prices.windows(2).all(|w| w[0] <= w[1]), "cheapest first: {prices:?}");

    let connect = |key: &str| json!({ "provider": "runpod", "values": { "api_key": key } });
    app.err_post("/api/cloud/connections", connect("rpa_bad_key"), 422, "cloud_auth_failed").await;
    let made: Value = app.created("/api/cloud/connections", connect("rpa_0123456789wxyz")).await;
    assert_eq!(
        (made["name"].as_str(), made["values"]["api_key"].as_str()),
        (Some("RunPod 2"), Some("••••wxyz"))
    );
    app.del(&format!("/api/cloud/connections/{}", made["id"].as_str().unwrap())).await;

    let run: Value = app.get("/api/runs/run_3c01").await;
    assert_eq!(
        (run["status"].as_str(), run["config"]["compute"]["connection_id"].as_str()),
        (Some("completed"), Some("cc_4d2a"))
    );
    assert_eq!(
        (&run["cloud"]["phase"], &run["cloud"]["ended_in"]),
        (&json!("released"), &json!("collecting"))
    );
    assert!(run["cloud"]["cost_usd"].as_f64().unwrap() > 0.0);
    let instances: Value = app.get("/api/cloud/instances").await;
    let i = &instances["instances"][0];
    assert_eq!((i["run_id"].as_str(), i["status"].as_str()), (Some("run_3c01"), Some("terminated")));
    assert_eq!(i["cost_usd"], run["cloud"]["cost_usd"]);

    let est: Value = app
        .post_ok(
            "/api/runs/estimate",
            json!({ "dataset_id": "ds_5a1e", "compute": { "connection_id": "cc_4d2a", "offer_id": "NVIDIA GeForce RTX 4090@secure" } }),
        )
        .await;
    assert_eq!((est["device"].as_str(), &est["cost"]["max_usd"]), (Some("cloud"), &json!(8.28)));
}

#[tokio::test]
async fn a_mock_cloud_run_hands_over_and_fails_when_its_instance_is_terminated() {
    let (store, app) = mock(MockCloud::On);
    let compute = json!({ "connection_id": "cc_4d2a", "offer_id": "NVIDIA RTX A4000@community" });
    let run: Value =
        app.created("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 3, "compute": compute })).await;
    let id = run["id"].as_str().unwrap().to_string();
    assert_eq!(
        (run["status"].as_str(), run["cloud"]["phase"].as_str()),
        (Some("queued"), Some("provisioning"))
    );
    assert!(run["queue_position"].is_null(), "outside the training queue");

    let mut sub = store.subscribe(&id).unwrap();
    let mut phases = Vec::new();
    let mut next_phase = async |want: CloudPhase| {
        store.pass_time(Duration::from_secs_f64(PHASE_S));
        while phases.last() != Some(&want) {
            let ev = tokio::time::timeout(Duration::from_secs(5), sub.events.recv()).await.unwrap().unwrap();
            if let RunEvent::Cloud(c) = ev
                && phases.last() != Some(&c.phase)
            {
                phases.push(c.phase);
            }
        }
        app.get::<Value>(&format!("/api/runs/{id}")).await
    };
    next_phase(CloudPhase::Booting).await;
    let syncing = next_phase(CloudPhase::Syncing).await;
    assert_eq!(
        (&syncing["status"], &syncing["cloud"]["phase"], &syncing["cloud"]["progress"]["total_bytes"]),
        (&json!("queued"), &json!("syncing"), &json!(48_000_000))
    );
    let training = next_phase(CloudPhase::Training).await;
    assert_eq!((&training["status"], &training["cloud"]["phase"]), (&json!("running"), &json!("training")));
    assert!(
        phases.ends_with(&[CloudPhase::Booting, CloudPhase::Syncing, CloudPhase::Training]),
        "{phases:?}"
    );
    let logs: Value = app.get(&format!("/api/runs/{id}/logs")).await;
    assert!(logs.to_string().contains("launching RTX A4000 at RunPod"), "{logs}");

    let instances: Value = app.get("/api/cloud/instances").await;
    let i = &instances["instances"][0];
    assert_eq!((i["run_id"].as_str(), i["status"].as_str()), (Some(id.as_str()), Some("running")));
    app.err_del("/api/cloud/connections/cc_4d2a", 409, "connection_in_use").await;
    let ended: Value = app
        .ok(common::empty_req("DELETE", &format!("/api/cloud/instances/{}", i["id"].as_str().unwrap())))
        .await;
    assert_eq!(ended["status"].as_str(), Some("terminated"));
    let lost = wait_async(&format!("run {id} failed"), Duration::from_secs(30), || async {
        let r: Value = app.get(&format!("/api/runs/{id}")).await;
        (r["status"] == "failed").then_some(r)
    })
    .await;
    assert_eq!(
        (lost["error_code"].as_str(), lost["cloud"]["phase"].as_str(), lost["cloud"]["ended_in"].as_str()),
        (Some("cloud_instance_lost"), Some("released"), Some("training"))
    );
    app.err_del("/api/cloud/instances/ci_none", 404, "instance_not_found").await;
    app.err_post(
        "/api/runs",
        json!({ "dataset_id": "ds_5a1e", "device": "cpu", "compute": compute }),
        400,
        "invalid_config",
    )
    .await;
}

#[tokio::test]
async fn folo_mock_cloud_none_and_off() {
    assert_eq!(
        (MockCloud::parse("NONE"), MockCloud::parse("off"), MockCloud::parse("")),
        (MockCloud::NoConnection, MockCloud::Off, MockCloud::On)
    );
    let (store, app) = mock(MockCloud::NoConnection);
    assert!(store.cloud_connections().unwrap().is_empty());
    assert_eq!(app.get::<Value>("/api/runs/run_3c01").await["cloud"]["phase"], "released");

    let (store, app) = mock(MockCloud::Off);
    assert!(!store.features().contains(&"cloud"));
    app.err_get("/api/cloud/providers", 501, "not_implemented").await;
    let run: Value = app.get("/api/runs/run_3c01").await;
    assert!(run.get("cloud").is_none() && run["config"].get("compute").is_none(), "{run}");
}
