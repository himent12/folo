//! The protocol: full flow under each supported revision, unsupported version, and result size limits.

use std::io::Write;
use std::time::Duration;

use base64::Engine as _;
use serde_json::{Value, json};

use super::harness::{
    ALL_TOOLS, Client, NEW, OLD, assert_match, s, spawn, spawn_old, tmp_dir, validate, varr, vs, vstr,
    yolo_files,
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
        let bad = c.request("resources/subscribe", json!({"uri": "folo://runs/nope"}));
        assert!(bad.get("error").is_some());
        None
    };

    c.check_tools(&ALL_TOOLS);
    let info = c.chk("folo_info", json!({}));
    assert!(info["mode"] == "mock" && varr(&info["scales"]).len() == 5);

    let res = c.result("resources/list", json!({}));
    let uris: Vec<&str> = varr(&res["resources"]).iter().map(|r| vs(&r["uri"])).collect();
    for want in [
        "folo://datasets/ds_5a1e",
        run_uri,
        "folo://runs/run_3c02/metrics",
        "folo://docs/MCP",
        "folo://system/throughput",
    ] {
        assert!(uris.contains(&want), "{want} missing");
    }
    let tmpl = c.result("resources/templates/list", json!({}));
    let ts = varr(&tmpl["resourceTemplates"]);
    let has_t = |u: &str| ts.iter().any(|t| t["uriTemplate"] == u);
    assert!(has_t("folo://datasets/{id}/images/{image_id}{?size}"));
    assert!(has_t("folo://estimate/{dataset_id}{?arch,epochs,batch,imgsz,device,amp}"));
    let docs_t = ts.iter().find(|t| t["uriTemplate"] == "folo://docs/{name}").unwrap();
    assert!(vs(&docs_t["description"]).contains("AGENT_COOKBOOK"));

    let doc = c.read("folo://docs/API");
    assert!(doc["mimeType"] == "text/markdown" && vs(&doc["text"]).contains("/api/datasets"));
    assert_eq!(c.read("folo://docs/AGENT_COOKBOOK")["mimeType"], "text/markdown");

    for (uri, needle) in [
        ("folo://docs/..%2F..%2FCargo.toml", None),
        ("folo://docs/api", Some("did you mean `folo://docs/API`?")),
        ("folo://datasets/ds_5a1f", Some("did you mean `ds_5a1e`")),
        ("folo://datasets/nope", None),
    ] {
        let e = c.read_err(uri);
        assert!(needle.is_none_or(|n| vs(&e["message"]).contains(n)), "{uri}: {e}");
    }

    let q = json!({"dataset_id": "ds_5a1e", "split": "val", "limit": 3, "include_boxes": true});
    let page = c.chk("list_dataset_images", q);
    assert!(varr(&page["items"]).len() == 3 && page["total"] == 200 && page["next_cursor"] == "o3");
    let p2 = c.chk("list_dataset_images", json!({"dataset_id": "ds_5a1e", "cursor": "o3", "limit": 1}));
    assert!(p2["items"][0].get("boxes").is_none());

    let img_id = vstr(&page["items"][0]["image_id"]);
    let side = |b: &[u8]| {
        let im = image::load_from_memory(b).unwrap();
        im.width().max(im.height())
    };
    let base_u = format!("folo://datasets/ds_5a1e/images/{img_id}");
    let (jpeg, small, orig) = (
        c.read_jpeg(&base_u),
        c.read_jpeg(&format!("{base_u}?size=64")),
        c.read_jpeg(&format!("{base_u}?size=original")),
    );
    assert!(jpeg[..2] == [0xFF, 0xD8] && side(&jpeg) <= 512 && side(&small) <= 64);
    assert!(side(&orig) >= side(&small));
    c.read_err(&format!("{base_u}?size=big"));

    let s1 = c.read_jpeg("folo://runs/run_2b02/samples/1");
    let s2 = c.read_jpeg("folo://runs/run_2b02/samples/1?tile=256");
    assert_eq!(image::load_from_memory(&s1).unwrap().width(), 640);
    assert_eq!(image::load_from_memory(&s2).unwrap().width(), 1024);

    let prompts = c.result("prompts/list", json!({}));
    let pnames: Vec<&str> = varr(&prompts["prompts"]).iter().map(|p| vs(&p["name"])).collect();
    assert_eq!(pnames, ["train_on_folder", "label_folder", "diagnose_run"]);
    let mut ptext = |n: &str, a: Value| {
        let r = c.result("prompts/get", json!({"name": n, "arguments": a}));
        vstr(&r["messages"][0]["content"]["text"])
    };
    let t1 = ptext("diagnose_run", json!({"run_id": "run_2b02"}));
    assert!(t1.contains("run_2b02") && t1.contains("TrainConfig"));
    let t2 = ptext("train_on_folder", json!({"folder_path": "D:/data/cats"}));
    assert!(t2.contains("register_dataset"));
    let t3 = ptext("label_folder", json!({"folder_path": "D:/photos/street", "classes": "car, person"}));
    assert!(t3.contains("create_label_job") && t3.contains(r#""classes":["car","person"]"#));
    assert!(t3.contains(r#""name":"street""#) && t3.contains("view_label_image"));
    for a in [
        json!({"name": "train_on_folder", "arguments": {}}),
        json!({"name": "label_folder", "arguments": {"folder_path": "x"}}),
    ] {
        assert_eq!(c.request("prompts/get", a)["error"]["code"], -32602);
    }

    // `create_synthetic_dataset` with progressToken vs without.
    let call =
        json!({"name": "create_synthetic_dataset", "arguments": {"name": "tiny", "images": 20, "imgsz": 64}});
    let id = c.start("tools/call", call, json!({"progressToken": "synth-1"}));
    let r = c.response(id);
    let vals: Vec<f64> = c
        .notes
        .iter()
        .filter(|n| n["method"] == "notifications/progress" && n["params"]["progressToken"] == "synth-1")
        .map(|n| n["params"]["progress"].as_f64().unwrap())
        .collect();
    assert!(!vals.is_empty() && vals.windows(2).all(|w| w[0] < w[1]) && *vals.last().unwrap() == 20.0);
    c.notes.retain(|n| n["method"] != "notifications/progress");
    let ds = r["result"]["structuredContent"].clone();
    validate(&c.schemas["create_synthetic_dataset"], &ds, "create_synthetic_dataset");
    let ds_id = vstr(&ds["id"]);
    assert_eq!(ds["splits"]["train"], 16);
    c.ok("create_synthetic_dataset", json!({"name": "tiny2", "images": 5, "imgsz": 64}));
    assert!(c.notes.iter().all(|n| n["method"] != "notifications/progress"));

    let folder = data_dir.join("reg");
    yolo_files(&folder);
    let first = c.chk("register_dataset", json!({"path": folder, "name": "reg"}));
    let again = c.call("register_dataset", json!({"path": folder.join("../reg"), "name": "reg2"}));
    assert_eq!(again["structuredContent"]["id"], first["id"]);
    assert!(vs(&again["content"][0]["text"]).contains("already registered"));

    let detail = c.chk("get_dataset", json!({"dataset_id": ds_id}));
    assert!(detail["stats"]["class_counts"].is_array() && detail["issues"] == json!([]));

    let cams = c.chk("get_dataset", json!({"dataset_id": "ds_7c2f"}));
    let (counts, issues) = (&cams["issue_counts"], varr(&cams["issues"]));
    let ranks: Vec<u8> = issues.iter().map(|i| u8::from(i["severity"] != "error")).collect();
    assert!(cams["issues_total"].as_u64().unwrap() >= 1 && counts["error"] == 3);
    assert_eq!(counts["by_kind"].get("empty_image").cloned().unwrap_or(json!(0)), counts["info"]);
    assert!(issues.iter().all(|i| i["severity"] != "info") && ranks.is_sorted());
    assert!(issues[0]["fix"].is_string() && issues[0]["line"].is_u64());
    let errors = c.chk("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "severity": "error"}));
    assert!(errors["total"] == 3 && varr(&errors["items"]).len() == 3 && errors["counts"] == *counts);
    let p = c.chk("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "severity": "error", "limit": 2}));
    assert!(varr(&p["items"]).len() == 2 && p["next_cursor"] == "o2");
    let p2 =
        c.chk("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "severity": "error", "cursor": "o2"}));
    assert_eq!(p2["items"][0], errors["items"][2]);
    let emp = c.chk("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "kind": "empty_image"}));
    assert_eq!(emp["total"], counts["info"]);

    let tr = json!({"dataset_id": ds_id, "epochs": 2, "batch": 4, "imgsz": 64, "name": "tiny-n"});
    let t = c.chk("train", tr);
    let run_id = vstr(&t["run_id"]);
    assert_eq!(t["status"], "queued");
    let q = c.chk("run_status", json!({"run_id": run_id, "log_lines": 5}));
    assert!(matches!(q["status"].as_str(), Some("queued" | "running")) && varr(&q["log"]).len() <= 5);
    let st = c.chk("run_status", json!({"run_id": "run_1a01", "log_lines": 5}));
    assert!(st["status"] == "completed" && st["last_epoch"]["epoch"].as_u64().unwrap() >= 1);
    let mid = vstr(&st["model_id"]);

    let pred =
        c.chk("predict", json!({"model_id": mid, "dataset_id": ds_id, "image_id": "000017", "conf": 0.1}));
    assert!(pred["boxes"].is_array() && pred["image"]["width"] == 64);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg);
    c.chk("predict", json!({"model_id": mid, "image_base64": b64, "max_det": 3}));

    for (f, b) in [("a.jpg", &jpeg[..]), ("b.jpg", &jpeg[..]), ("c.jpg", b"not an image")] {
        std::fs::write(data_dir.join(f), b).unwrap();
    }
    c.chk("predict", json!({"model_id": mid, "image_path": "a.jpg"}));

    let bc = json!({"name": "predict_batch", "arguments": {"model_id": mid, "glob": "*.jpg"}});
    let id = c.start("tools/call", bc, json!({"progressToken": 7}));
    let r = c.response(id)["result"].clone();
    assert_ne!(r["isError"], json!(true));
    let batch = r["structuredContent"].clone();
    validate(&c.schemas["predict_batch"], &batch, "predict_batch");
    assert!(batch["processed"] == 2 && batch["failed"][0]["code"] == "image_decode_failed");
    let link = varr(&r["content"]).iter().find(|c| c["type"] == "resource_link").unwrap();
    assert_eq!(link["uri"], batch["details_uri"]);
    assert!(
        c.notes.iter().any(|n| n["method"] == "notifications/progress" && n["params"]["progressToken"] == 7)
    );
    c.notes.retain(|n| n["method"] != "notifications/progress");
    assert_eq!(varr(&c.read_json(vs(&batch["details_uri"]))["images"]).len(), 3);

    let val = c.chk("val", json!({"model_id": mid, "dataset_id": ds_id}));
    assert!(val["images"] == 4 && val["dataset_name"].is_string());
    c.chk("export", json!({"model_id": mid, "format": "onnx"}));
    assert_eq!(varr(&c.chk("list_models", json!({"limit": 2}))["items"]).len(), 2);
    let models = c.chk("list_models", json!({"limit": 200}));
    let item = |id: &str| varr(&models["items"]).iter().find(|m| m["id"] == id).unwrap().clone();
    assert_match(&item("m_31ab"), json!({"head": "o2o"}));
    assert_match(&item("m_31aa"), json!({"head": "o2m"}));
    let m1 = item("m_53d1");
    assert_eq!(m1["trained_with"], json!({"amp": true, "imgsz": 640, "epochs": 80}));
    assert_match(&m1, json!({"precision": "f32", "fused": false}));
    assert_match(&item("m_53d2"), json!({"trained_with": null, "precision": "f16", "fused": true}));

    let comp = c.chk("list_runs", json!({"status": "completed"}));
    assert!(varr(&comp["items"]).iter().all(|r| r["status"] == "completed"));
    let cmp = c.chk("compare_runs", json!({"run_ids": [run_id, "run_2b02"]}));
    assert!(cmp["config_diff"]["dataset_id"].is_array());

    assert_eq!(c.read_json("folo://system/throughput")["training"][0]["source"], "measured");
    let est = c.read_json("folo://estimate/ds_5a1e?epochs=50");
    assert!(est["source"] == "measured" && est["confidence"] == "high");
    assert!(est["est_total_s_low"].as_f64() < est["est_total_s"].as_f64());
    assert_eq!(c.read_json("folo://estimate/ds_5a1e?device=cpu&imgsz=320")["source"], "reference");
    for bad in
        ["folo://estimate/nope", "folo://estimate/ds_5a1e?lr0=1", "folo://estimate/ds_5a1e?epochs=many"]
    {
        c.read_err(bad);
    }
    c.chk("list_datasets", json!({}));
    let running = c.chk("list_runs", json!({"status": "running", "limit": 1}));
    if let Some(r) = varr(&running["items"]).first() {
        c.chk("stop_run", json!({"run_id": r["id"]}));
    }

    // Tool errors & JSON-RPC protocol errors.
    for (tool, args, code) in [
        ("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "kind": "typo"}), "invalid_arguments"),
        ("list_dataset_issues", json!({"dataset_id": "ds_7c2f", "severity": "fatal"}), "invalid_arguments"),
        ("list_datasets", json!({"limit": "many"}), "invalid_arguments"),
        ("get_dataset", json!({}), "invalid_arguments"),
        ("list_datasets", json!({"limit": 500}), "invalid_arguments"),
        ("predict", json!({"model_id": mid}), "invalid_arguments"),
        ("compare_runs", json!({"run_ids": [run_id]}), "invalid_arguments"),
        ("reorder_run", json!({"run_id": "run_2b02", "position": 1}), "run_not_queued"),
        ("reorder_run", json!({"run_id": run_id, "action": "up", "position": 1}), "invalid_arguments"),
        ("reorder_run", json!({"run_id": run_id, "position": 0}), "invalid_arguments"),
        ("reorder_run", json!({"run_id": "run_none", "action": "top"}), "run_not_found"),
        ("train", json!({"dataset_id": ds_id, "resume_run_id": run_id}), "not_implemented"),
        ("train", json!({"resume_run_id": 7}), "invalid_arguments"),
        ("list_runs", json!({"state": "running"}), "invalid_arguments"),
        ("train", json!({"dataset_id": ds_id, "arch": "folo-q"}), "invalid_config"),
        ("val", json!({"model_id": mid, "dataset_id": ds_id, "split": "test"}), "invalid_dataset"),
    ] {
        c.tool_error(tool, args, code);
    }
    let e = c.tool_error("get_dataset", json!({"dataset_id": "nope"}), "dataset_not_found");
    assert!(vs(&e["hint"]).contains("list_datasets"));
    let e = c.tool_error("train", json!({"dataset_id": ds_id, "epochs": 1, "lr": 0.1}), "invalid_arguments");
    assert!(vs(&e["message"]).contains("unknown argument `lr`; did you mean `lr0`?"));
    let e =
        c.tool_error("train", json!({"dataset_id": ds_id, "augment": {"mosiac": 0}}), "invalid_arguments");
    assert!(vs(&e["message"]).contains("augment.mosiac"));

    for (method, params, code, needle) in [
        ("tools/call", json!({"name": "no_such_tool", "arguments": {}}), -32602, None),
        ("tools/call", json!({"name": "predcit", "arguments": {}}), -32602, Some("did you mean `predict`?")),
        (
            "prompts/get",
            json!({"name": "diagnose_runs", "arguments": {}}),
            -32602,
            Some("did you mean `diagnose_run`?"),
        ),
        ("no/such/method", json!({}), -32601, None),
    ] {
        let r = c.request(method, params);
        assert_eq!(r["error"]["code"], code, "{r}");
        assert!(needle.is_none_or(|n| vs(&r["error"]["message"]).contains(n)), "{r}");
    }

    assert_eq!(c.chk("cloud_connections", json!({}))["connections"][0]["id"], "cc_4d2a");
    let offers = c.chk("cloud_offers", json!({"connection_id": "cc_4d2a"}));
    assert!(varr(&offers["offers"]).len() > 1);
    c.tool_error("cloud_offers", json!({"connection_id": "cc_none"}), "connection_not_found");
    let insts = c.chk("cloud_instances", json!({}));
    let seeded = varr(&insts["instances"]).iter().find(|i| i["run_id"] == "run_3c01").unwrap();
    let term = c.chk("cloud_terminate", json!({"instance_id": seeded["id"]}));
    assert_match(&term, json!({"status": "terminated", "ended": seeded["ended"]}));
    c.tool_error("cloud_terminate", json!({"instance_id": "ci_none"}), "instance_not_found");

    let update =
        c.notification(Duration::from_secs(20), |n| n["method"] == "notifications/resources/updated");
    assert_eq!(update["params"]["uri"], run_uri);
    if let Some(listen) = subscribed {
        assert_eq!(update["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"], json!(listen));
        let cancel =
            json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": listen}});
        c.send(&cancel);
    } else {
        c.result("resources/unsubscribe", json!({"uri": run_uri}));
    }
    let epochs = c.read_json(&format!("{run_uri}/epochs"));
    assert!(epochs["epochs"].is_array() && epochs.get("steps").is_none());
    let snap = c.read_json(run_uri);
    assert!(snap["run"]["id"] == "run_3c02" && snap["revision"].as_u64().unwrap() >= 1);
    writeln!(c.stdin, "this is not json").unwrap();
    c.ok("folo_info", json!({}));
}

#[test]
fn invalid_request_returns_32600_with_null_id() {
    let mut c = spawn_old(&["--mock"]);
    c.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    c.send(&json!({}));
    let err = c.invalid_request_error();
    assert!(err["jsonrpc"] == "2.0" && err.get("id") == Some(&Value::Null) && err["error"]["code"] == -32600);
    assert!(c.result("ping", json!({})).is_object());
    c.finish();
}

#[test]
fn revision_2025_11_25() {
    let dir = tmp_dir("old");
    let mut c = spawn(&["--mock", "--data-dir", s(&dir)], None);
    let init = c.result(
        "initialize",
        json!({"protocolVersion": OLD, "capabilities": {}, "clientInfo": {"name": "folo-test", "version": "1"}}),
    );
    assert_match(
        &init,
        json!({"protocolVersion": OLD, "serverInfo": {"name": "folo"}, "capabilities": {"tools": {"listChanged": false}, "resources": {"subscribe": true}}}),
    );
    assert!(init["capabilities"]["prompts"].is_object() && init["capabilities"]["logging"].is_object());
    c.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    assert_eq!(c.request("subscriptions/listen", json!({"notifications": {}}))["error"]["code"], -32601);
    full_flow(&mut c, &dir);
    c.finish();
}

#[test]
fn revision_2026_07_28() {
    let dir = tmp_dir("new");
    let mut c = spawn(&["--mock", "--data-dir", s(&dir)], Some(NEW));
    assert_eq!(c.ok("folo_info", json!({}))["mode"], "mock");
    let disc = c.result("server/discover", json!({}));
    let sup = varr(&disc["supportedVersions"]);
    assert!(sup.contains(&json!(NEW)) && sup.contains(&json!(OLD)));
    assert_eq!(disc["capabilities"]["resources"]["subscribe"], true);
    let meta = json!({"io.modelcontextprotocol/protocolVersion": "2099-01-01"});
    let id = c.start("tools/call", json!({"name": "folo_info", "arguments": {}}), meta);
    assert!(c.response(id)["error"]["code"].is_i64());
    let sub = c.request("resources/subscribe", json!({"uri": "folo://runs/run_3c02"}));
    assert_eq!(sub["error"]["code"], -32601);
    full_flow(&mut c, &dir);
    c.finish();
}

#[test]
fn unsupported_version_before_anything_else() {
    let mut c = spawn(&["--mock"], Some("2099-01-01"));
    let r = c.request("tools/call", json!({"name": "folo_info", "arguments": {}}));
    assert!(r["error"]["code"].is_i64() && r["error"]["data"].to_string().contains(NEW));
    c.finish();
}

#[test]
fn results_stay_under_the_size_limit() {
    let mut c = spawn_old(&["--mock"]);
    let (long, classes) = ("x".repeat(200), (0..81).map(|i| format!("c{i}")).collect::<Vec<_>>());
    for (tool, args) in [
        ("create_synthetic_dataset", json!({"name": long, "images": 5})),
        ("create_synthetic_dataset", json!({"name": "n", "images": 5, "classes": classes})),
        ("train", json!({"dataset_id": "ds_5a1e", "name": long})),
    ] {
        c.tool_error(tool, args, "invalid_arguments");
    }
    let huge = "q".repeat(40_000);
    let r1 = c.call("list_datasets", json!({"cursor": huge}));
    assert!(r1["isError"] == true && serde_json::to_vec(&r1).unwrap().len() < 4096);
    let r2 = c.call("get_dataset", json!({"dataset_id": huge}));
    assert!(serde_json::to_vec(&r2).unwrap().len() < 4096);

    let (classes, name) = ((0..80).map(|i| format!("{i:0>64}")).collect::<Vec<_>>(), "y".repeat(128));
    for _ in 0..3 {
        let a = json!({"name": name, "images": 5, "imgsz": 64, "classes": classes});
        c.ok("create_synthetic_dataset", a);
    }
    let page = c.ok("list_datasets", json!({"limit": 200}));
    assert_eq!(page["total"], 6);
    let (mut seen, mut cursor) = (varr(&page["items"]).len(), page["next_cursor"].clone());
    while let Some(cur) = cursor.as_str().map(str::to_string) {
        let p = c.ok("list_datasets", json!({"cursor": cur, "limit": 200}));
        seen += varr(&p["items"]).len();
        cursor = p["next_cursor"].clone();
    }
    assert_eq!(seen, 6);
    c.finish();
}

#[test]
fn resources_list_handles_large_cursors_without_overflow() {
    let mut c = spawn_old(&["--mock"]);
    assert!(!varr(&c.result("resources/list", json!({}))["resources"]).is_empty());
    for cursor in [format!("o{}", usize::MAX - 95), format!("o{}", usize::MAX)] {
        let r = c.result("resources/list", json!({"cursor": cursor}));
        assert!(r["resources"] == json!([]) && r.get("nextCursor").is_none_or(Value::is_null));
    }
    c.finish();
}
