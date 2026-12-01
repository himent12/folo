//! `/api/cloud` over HTTP.

use folo_cloud::ErrorKind;
use folo_server::{Options, Server, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, empty_req, walk_files};
use super::harness::{Call, Fault, SECRET, TestCloud, dataset, fast, finished, no_gpu, plane, until};

#[tokio::test(flavor = "multi_thread")]
async fn the_cloud_routes_check_redact_cache_and_refuse() {
    no_gpu();
    let t = TestDir::new("cloud-routes");
    let home = t.join("home");
    let cloud = TestCloud::new(&t.join("workers"));
    let store = plane(&home, &cloud, fast());
    let c = Http(Server::new(store.clone(), Options::default()).router());

    assert!(c.get::<Value>("/api/system").await["features"].as_array().unwrap().iter().any(|f| f == "cloud"));
    assert_eq!(c.get::<Value>("/api/cloud/providers").await["providers"][0]["id"], "test");

    let conn = |values: Value| json!({ "provider": "test", "values": values });
    c.err_posts(
        "/api/cloud/connections",
        &[
            (json!({ "provider": "nope", "values": {} }), 404, "provider_not_found", ""),
            (conn(json!({})), 400, "invalid_body", "api_key"),
            (conn(json!({ "api_key": SECRET, "region": "x" })), 400, "invalid_body", "region"),
            (conn(json!({ "api_key": "bad-key-0123" })), 422, "cloud_auth_failed", ""),
        ],
    )
    .await;
    assert!(!home.join("cloud/connections.json").exists());

    let c1: Value = c.created("/api/cloud/connections", conn(json!({ "api_key": SECRET }))).await;
    assert_eq!(
        (c1["name"].as_str(), c1["values"]["api_key"].as_str()),
        (Some("Test cloud"), Some("••••6789"))
    );
    let id = c1["id"].as_str().unwrap().to_string();
    let c2: Value = c.created("/api/cloud/connections", conn(json!({ "api_key": "short" }))).await;
    assert_eq!((c2["name"].as_str(), c2["values"]["api_key"].as_str()), (Some("Test cloud 2"), Some("••••")));

    cloud.fail(Call::Check, Fault::Fail(ErrorKind::Auth), 1);
    let chk: Value = c.post_empty(&format!("/api/cloud/connections/{id}/check")).await;
    assert!(chk["status"] == "error" && chk["error"].as_str().unwrap().contains("refuses Check"));
    let chk: Value = c.post_empty(&format!("/api/cloud/connections/{id}/check")).await;
    assert_eq!((chk["status"].as_str(), chk["error"].as_str()), (Some("ok"), None));
    c.err(empty_req("POST", "/api/cloud/connections/cc_none/check"), 404, "connection_not_found").await;

    let offers = format!("/api/cloud/connections/{id}/offers");
    let (first, second): (Value, Value) = (c.get(&offers).await, c.get(&offers).await);
    assert_eq!(
        (first["offers"][0]["id"].as_str(), &first["fetched"], cloud.calls(Call::Offers)),
        (Some("cpu@test"), &second["fetched"], 1)
    );
    let _: Value = c.get(&format!("{offers}?refresh=true")).await;
    assert_eq!(cloud.calls(Call::Offers), 2);

    let ds = dataset(&store);
    let run_body = |compute: Value, extra: Value| {
        let mut body =
            json!({ "dataset_id": ds.id, "epochs": 1, "batch": 4, "imgsz": 64, "compute": compute });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    let comp = |o: &str| json!({ "connection_id": id, "offer_id": o });
    for (co, ex, st, code) in [
        (
            json!({ "connection_id": "cc_none", "offer_id": "cpu@test" }),
            json!({}),
            404,
            "connection_not_found",
        ),
        (comp("gone@test"), json!({}), 404, "offer_not_found"),
        (comp("cpu@test"), json!({ "device": "cpu" }), 400, "invalid_config"),
        (
            json!({ "connection_id": id, "offer_id": "cpu@test", "max_hours": 1000 }),
            json!({}),
            400,
            "invalid_config",
        ),
        (
            json!({ "connection_id": id, "offer_id": "cpu@test", "disk_gb": 5 }),
            json!({}),
            400,
            "invalid_config",
        ),
    ] {
        c.err_post("/api/runs", run_body(co, ex), st, code).await;
    }
    assert!(store.list_runs().unwrap().is_empty());

    let est: Value = c.post_ok("/api/runs/estimate", run_body(comp("cpu@test"), json!({}))).await;
    assert_eq!(
        (est["device"].as_str(), est["source"].as_str(), est["confidence"].as_str(), &est["cost"]["max_usd"]),
        (Some("cloud"), Some("reference"), Some("low"), &json!(4.32))
    );
    assert!(est["cost"]["est_usd"].as_f64().unwrap() <= est["cost"]["est_usd_high"].as_f64().unwrap());

    cloud.hold(Call::State);
    let r: Value = c.created("/api/runs", run_body(comp("cpu@test"), json!({}))).await;
    let rid = r["id"].as_str().unwrap().to_string();
    assert!(
        c.err_del(&format!("/api/cloud/connections/{id}"), 409, "connection_in_use")
            .await
            .message
            .contains(&rid)
    );
    let inst =
        until("instance", || store.cloud_instances().unwrap().into_iter().find(|i| i.provider_ref.is_some()));
    cloud.release(Call::State);
    let i: Value = c.ok(empty_req("DELETE", &format!("/api/cloud/instances/{}", inst.id))).await;
    assert_eq!(i["status"], "terminated");
    let again: Value = c.ok(empty_req("DELETE", &format!("/api/cloud/instances/{}", inst.id))).await;
    assert_eq!(again["ended"], i["ended"]);
    c.err_del("/api/cloud/instances/ci_none", 404, "instance_not_found").await;
    assert_eq!(finished(&store, &rid).error_code.as_deref(), Some("cloud_instance_lost"));
    assert_eq!(c.get::<Value>("/api/cloud/instances").await["instances"].as_array().unwrap().len(), 1);
    c.del(&format!("/api/cloud/connections/{}", c2["id"].as_str().unwrap())).await;
    let list: Value = c.get("/api/cloud/connections").await;
    assert_eq!(list["connections"].as_array().unwrap().len(), 1);

    let logs: Value = c.get(&format!("/api/runs/{rid}/logs?limit=5000")).await;
    assert!(!logs.to_string().contains(SECRET) && !list.to_string().contains(SECRET));
    let with_secret: Vec<_> = walk_files(&home)
        .into_iter()
        .filter(|p| std::fs::read(p).is_ok_and(|b| b.windows(SECRET.len()).any(|w| w == SECRET.as_bytes())))
        .collect();
    assert_eq!(with_secret, [home.join("cloud/connections.json")]);
    assert!(!format!("{:?}", store.cloud_connections().unwrap()).contains(SECRET));
}
