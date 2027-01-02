//! The protocol: full flow under each supported revision, unsupported version, and result size limits.

use std::io::Write;
use std::time::Duration;

use base64::Engine as _;
use serde_json::{Value, json};

use super::harness::{
    ALL_TOOLS, Client, NEW, OLD, assert_match, s, spawn, spawn_old, tmp_dir, varr, vs, vstr, yolo_files,
};

fn full_flow(c: &mut Client, data_dir: &std::path::Path) {
    let run_uri = "folo://runs/run_3c02";
    let subscribed = if c.inline.is_some() {
        let p = json!({"notifications": {"resourceSubscriptions": [run_uri, "folo://nope"]}});
        let listen = c.start("subscriptions/listen", p, json!({}));
        let ack = c.notification(Duration::from_secs(10), |n| {
            n["method"] == "notifications/subscriptions/acknowledged"
        });
        assert_eq!(ack["params"]["notifications"]["resourceSubscriptions"], json!([run_uri]));
        Some(listen)
    } else {
        assert!(c.result("resources/subscribe", json!({"uri": run_uri})).is_object());
        assert!(c.request("resources/subscribe", json!({"uri": "folo://runs/nope"})).get("error").is_some());
        None
    };

    c.check_tools(&ALL_TOOLS);
    let info = c.chk0("folo_info");
    assert!(info["mode"] == "mock" && varr(&info["scales"]).len() == 5);

    let rlist = c.res0("resources/list");
    let uris = super::harness::vmap_str(&rlist["resources"], "uri");
    for want in [
        "folo://datasets/ds_5a1e",
        run_uri,
        "folo://runs/run_3c02/metrics",
        "folo://docs/MCP",
        "folo://system/throughput",
    ] {
        assert!(uris.contains(&want), "{want} missing");
    }
    let rtpls = c.res0("resources/templates/list");
    let ts = varr(&rtpls["resourceTemplates"]);
    assert!(ts.iter().any(|t| t["uriTemplate"] == "folo://datasets/{id}/images/{image_id}{?size}"));
    assert!(
        vs(&ts.iter().find(|t| t["uriTemplate"] == "folo://docs/{name}").unwrap()["description"])
            .contains("AGENT_COOKBOOK")
    );
    assert!(vs(&c.read("folo://docs/API")["text"]).contains("/api/datasets"));
    for (uri, needle) in [
        ("folo://docs/..%2F..%2FCargo.toml", None),
        ("folo://docs/api", Some("folo://docs/API")),
        ("folo://datasets/ds_5a1f", Some("ds_5a1e")),
    ] {
        let e = c.read_err(uri);
        assert!(needle.is_none_or(|n| vs(&e["message"]).contains(n)), "{uri}: {e}");
    }

    // Images, samples, prompts, synthetic dataset progress, register dedup, issues.
    let page = c.chk(
        "list_dataset_images",
        json!({"dataset_id": "ds_5a1e", "split": "val", "limit": 3, "include_boxes": true}),
    );
    assert!(varr(&page["items"]).len() == 3 && page["total"] == 200 && page["next_cursor"] == "o3");
    let img_id = vstr(&page["items"][0]["image_id"]);
    let base_u = format!("folo://datasets/ds_5a1e/images/{img_id}");
    let (jpeg, small) = (c.read_jpeg(&base_u), c.read_jpeg(&format!("{base_u}?size=64")));
    assert!(jpeg[..2] == [0xFF, 0xD8] && image::load_from_memory(&small).unwrap().width() <= 64);
    c.read_err(&format!("{base_u}?size=big"));
    assert_eq!(
        image::load_from_memory(&c.read_jpeg("folo://runs/run_2b02/samples/1?tile=256")).unwrap().width(),
        1024
    );

    assert_eq!(
        super::harness::vmap_str(&c.res0("prompts/list")["prompts"], "name"),
        ["train_on_folder", "label_folder", "diagnose_run"]
    );
    assert!(vs(&c.result("prompts/get", json!({"name": "diagnose_run", "arguments": {"run_id": "run_2b02"}}))["messages"][0]["content"]["text"]).contains("TrainConfig"));
    assert!(vs(&c.result("prompts/get", json!({"name": "label_folder", "arguments": {"folder_path": "D:/photos/street", "classes": "car, person"}}))["messages"][0]["content"]["text"]).contains("create_label_job"));
    c.rpc_errors(&[("prompts/get", json!({"name": "train_on_folder", "arguments": {}}), -32602, None, None)]);

    let (r, vals) = c.call_with_progress(
        "create_synthetic_dataset",
        json!({"name": "tiny", "images": 20, "imgsz": 64}),
        json!("synth-1"),
    );
    assert!(!vals.is_empty() && *vals.last().unwrap() == 20.0);
    let ds_id = vstr(&r["structuredContent"]["id"]);
    let folder = data_dir.join("reg");
    yolo_files(&folder);
    let first = c.chk("register_dataset", json!({"path": folder, "name": "reg"}));
    let again = c.call("register_dataset", json!({"path": folder.join("../reg"), "name": "reg2"}));
    assert!(
        again["structuredContent"]["id"] == first["id"]
            && vs(&again["content"][0]["text"]).contains("already registered")
    );

    let cams = c.chk("get_dataset", json!({"dataset_id": "ds_7c2f"}));
    assert_eq!(cams["issue_counts"]["error"], 3);
    let errors =
        c.chk("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "severity": "error", "limit": 2}));
    assert!(errors["total"] == 3 && errors["next_cursor"] == "o2");

    // Train, predict (base64 + batch progress), throughput/estimate resources, errors, and cloud tools.
    let run_id = vstr(
        &c.chk("train", json!({"dataset_id": ds_id, "epochs": 2, "batch": 4, "imgsz": 64, "name": "tiny-n"}))
            ["run_id"],
    );
    let mid = vstr(&c.chk("run_status", json!({"run_id": "run_1a01", "log_lines": 5}))["model_id"]);
    c.chk("predict", json!({"model_id": mid, "image_base64": base64::engine::general_purpose::STANDARD.encode(&jpeg), "max_det": 3}));
    for (f, b) in [("a.jpg", &jpeg[..]), ("c.jpg", b"not an image")] {
        std::fs::write(data_dir.join(f), b).unwrap();
    }
    let (br, bvals) =
        c.call_with_progress("predict_batch", json!({"model_id": mid, "glob": "*.jpg"}), json!(7));
    let batch = &br["structuredContent"];
    assert!(
        batch["processed"] == 1 && batch["failed"][0]["code"] == "image_decode_failed" && !bvals.is_empty()
    );
    assert_eq!(varr(&c.read_json(vs(&batch["details_uri"]))["images"]).len(), 2);
    assert_eq!(c.read_json("folo://system/throughput")["training"][0]["source"], "measured");
    assert_eq!(c.read_json("folo://estimate/ds_5a1e?epochs=50")["source"], "measured");
    c.read_err("folo://estimate/nope");

    // Representative tool & JSON-RPC errors + typo suggestions + cloud tools.
    c.tool_errors(&[
        ("list_datasets", json!({"limit": 500}), "invalid_arguments"),
        ("reorder_run", json!({"run_id": "run_2b02", "action": "top"}), "run_not_queued"),
        ("train", json!({"dataset_id": ds_id, "resume_run_id": run_id}), "not_implemented"),
        ("train", json!({"dataset_id": ds_id, "arch": "folo-q"}), "invalid_config"),
    ]);
    assert!(
        vs(&c.tool_error("get_dataset", json!({"dataset_id": "nope"}), "dataset_not_found")["hint"])
            .contains("list_datasets")
    );
    assert!(
        vs(&c.tool_error("train", json!({"dataset_id": ds_id, "epochs": 1, "lr": 0.1}), "invalid_arguments")
            ["message"])
        .contains("did you mean `lr0`?")
    );
    c.rpc_errors(&[
        (
            "tools/call",
            json!({"name": "predcit", "arguments": {}}),
            -32602,
            Some("did you mean `predict`?"),
            None,
        ),
        ("no/such/method", json!({}), -32601, None, None),
    ]);

    assert_eq!(c.chk0("cloud_connections")["connections"][0]["id"], "cc_4d2a");
    assert!(varr(&c.chk("cloud_offers", json!({"connection_id": "cc_4d2a"}))["offers"]).len() > 1);
    let insts = c.chk0("cloud_instances");
    let seeded = varr(&insts["instances"]).iter().find(|i| i["run_id"] == "run_3c01").unwrap();
    assert_match(
        &c.chk("cloud_terminate", json!({"instance_id": seeded["id"]})),
        json!({"status": "terminated"}),
    );
    c.tool_error("cloud_terminate", json!({"instance_id": "ci_none"}), "instance_not_found");

    // Resource update notification, unsubscribe/cancel, epochs resource, malformed stdin recovery.
    let update =
        c.notification(Duration::from_secs(20), |n| n["method"] == "notifications/resources/updated");
    assert_eq!(update["params"]["uri"], run_uri);
    if let Some(listen) = subscribed {
        assert_eq!(update["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"], json!(listen));
        c.send(
            &json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": listen}}),
        );
    } else {
        c.result("resources/unsubscribe", json!({"uri": run_uri}));
    }
    assert!(c.read_json(&format!("{run_uri}/epochs"))["epochs"].is_array());
    assert_eq!(c.read_json(run_uri)["run"]["id"], "run_3c02");
    writeln!(c.stdin, "this is not json").unwrap();
    c.ok0("folo_info");
}

#[test]
fn revision_2025_11_25() {
    let dir = tmp_dir("old");
    let mut c = spawn(&["--mock", "--data-dir", s(&dir)], None);
    let init = c.result("initialize", json!({"protocolVersion": OLD, "capabilities": {}, "clientInfo": {"name": "folo-test", "version": "1"}}));
    assert_match(
        &init,
        json!({"protocolVersion": OLD, "serverInfo": {"name": "folo"}, "capabilities": {"tools": {"listChanged": false}, "resources": {"subscribe": true}}}),
    );
    c.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    assert_eq!(c.request("subscriptions/listen", json!({"notifications": {}}))["error"]["code"], -32601);
    full_flow(&mut c, &dir);
    c.finish();
}

#[test]
fn revision_2026_07_28() {
    let dir = tmp_dir("new");
    let mut c = spawn(&["--mock", "--data-dir", s(&dir)], Some(NEW));
    assert_eq!(c.ok0("folo_info")["mode"], "mock");
    let disc = c.res0("server/discover");
    let sup = varr(&disc["supportedVersions"]);
    assert!(
        sup.contains(&json!(NEW))
            && sup.contains(&json!(OLD))
            && disc["capabilities"]["resources"]["subscribe"] == true
    );
    let id = c.start(
        "tools/call",
        json!({"name": "folo_info", "arguments": {}}),
        json!({"io.modelcontextprotocol/protocolVersion": "2099-01-01"}),
    );
    assert!(c.response(id)["error"]["code"].is_i64());
    assert_eq!(
        c.request("resources/subscribe", json!({"uri": "folo://runs/run_3c02"}))["error"]["code"],
        -32601
    );
    full_flow(&mut c, &dir);
    c.finish();
}

#[test]
fn protocol_errors_unsupported_version_size_limits_and_large_cursors() {
    // 1. Unsupported version rejected immediately.
    let mut u = spawn(&["--mock"], Some("2099-01-01"));
    let r = u.request("tools/call", json!({"name": "folo_info", "arguments": {}}));
    assert!(r["error"]["code"].is_i64() && r["error"]["data"].to_string().contains(NEW));
    u.finish();

    // 2. Invalid request -> -32600 with null id; huge inputs/errors stay < 4 KB; pagination & large cursors.
    let mut c = spawn_old(&["--mock"]);
    c.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    c.send(&json!({}));
    let err = c.invalid_request_error();
    assert!(err["jsonrpc"] == "2.0" && err.get("id") == Some(&Value::Null) && err["error"]["code"] == -32600);
    assert!(c.res0("ping").is_object());

    let (long, classes) = ("x".repeat(200), (0..81).map(|i| format!("c{i}")).collect::<Vec<_>>());
    c.tool_errors(&[
        ("create_synthetic_dataset", json!({"name": long, "images": 5}), "invalid_arguments"),
        (
            "create_synthetic_dataset",
            json!({"name": "n", "images": 5, "classes": classes}),
            "invalid_arguments",
        ),
        ("train", json!({"dataset_id": "ds_5a1e", "name": long}), "invalid_arguments"),
    ]);
    let huge = "q".repeat(40_000);
    for (tool, args) in
        [("list_datasets", json!({"cursor": huge})), ("get_dataset", json!({"dataset_id": huge}))]
    {
        let r = c.call(tool, args);
        assert!(r["isError"] == true && serde_json::to_vec(&r).unwrap().len() < 4096);
    }

    let (big_classes, name) = ((0..80).map(|i| format!("{i:0>64}")).collect::<Vec<_>>(), "y".repeat(128));
    for _ in 0..3 {
        c.ok(
            "create_synthetic_dataset",
            json!({"name": name, "images": 5, "imgsz": 64, "classes": big_classes}),
        );
    }
    let page = c.ok("list_datasets", json!({"limit": 200}));
    let (mut seen, mut cursor) = (varr(&page["items"]).len(), page["next_cursor"].clone());
    while let Some(cur) = cursor.as_str().map(str::to_string) {
        let p = c.ok("list_datasets", json!({"cursor": cur, "limit": 200}));
        seen += varr(&p["items"]).len();
        cursor = p["next_cursor"].clone();
    }
    assert_eq!(seen, 6);

    for cur in [format!("o{}", usize::MAX - 95), format!("o{}", usize::MAX)] {
        let res = c.result("resources/list", json!({"cursor": cur}));
        assert!(res["resources"] == json!([]) && res.get("nextCursor").is_none_or(Value::is_null));
    }
    c.finish();
}
