//! Proxy mode: forwarding to `folo serve`, and its token.

use std::process::Stdio;

use serde_json::json;

use super::common::DEFAULT_TIMEOUT;
use super::harness::{ALL_TOOLS, assert_match, folo_cmd, spawn_old, spawn_serve, varr, vs, vstr};

#[test]
fn proxy_mode_forwards_to_folo_serve() {
    let mut srv = folo_cmd();
    srv.args(["serve", "--mock", "--port", "0", "--json"]).env("RUST_LOG", "warn");
    let (served, _) = spawn_serve(srv, DEFAULT_TIMEOUT, false);
    let url = served.url.as_str();

    let mut c = spawn_old(&["--server", url]);
    c.check_tools(&ALL_TOOLS);
    assert_match(&c.chk("folo_info", json!({})), json!({"mode": "proxy", "server": url}));
    assert_match(&c.chk("list_datasets", json!({"limit": 1})), json!({"total": 3, "next_cursor": "o1"}));
    c.chk("get_dataset", json!({"dataset_id": "ds_7c2f"}));
    let imgs = c.chk("list_dataset_images", json!({"dataset_id": "ds_7c2f", "split": "test", "limit": 2}));
    assert_eq!(imgs["total"], 100);
    let img_id = vstr(&imgs["items"][0]["image_id"]);

    let img = c.read(&format!("folo://datasets/ds_7c2f/images/{img_id}"));
    assert_eq!(img["mimeType"], "image/jpeg");
    let p = c.chk("predict", json!({"model_id": "m_31aa", "dataset_id": "ds_5a1e", "image_id": "000001"}));
    assert_eq!(p["model_id"], "m_31aa");
    let p = c.chk("predict", json!({"model_id": "m_31aa", "image_base64": img["blob"]}));
    assert_eq!(p["image"]["width"], 512);
    let full = c.read(&format!("folo://datasets/ds_7c2f/images/{img_id}?size=original"));
    let p = c.chk("predict", json!({"model_id": "m_31aa", "image_base64": full["blob"]}));
    assert_eq!(p["image"]["width"], 1280);

    c.chk("val", json!({"model_id": "m_31aa", "dataset_id": "ds_5a1e"}));
    let st = c.chk("run_status", json!({"run_id": "run_2b02"}));
    assert!(st["status"] == "stopped" && !varr(&st["log"]).is_empty());
    c.chk("compare_runs", json!({"run_ids": ["run_2b02", "run_2b03"]}));

    let offers = c.chk("cloud_offers", json!({"connection_id": "cc_4d2a", "refresh": true}));
    assert!(varr(&offers["offers"]).len() > 1);
    let seeded = c.chk("cloud_instances", json!({}))["instances"][0]["id"].clone();
    c.chk("cloud_terminate", json!({"instance_id": seeded}));
    c.tool_error("cloud_terminate", json!({"instance_id": "ci_none"}), "instance_not_found");

    let t = c.chk("train", json!({"dataset_id": "ds_5a1e", "epochs": 1}));
    assert_eq!(c.chk("stop_run", json!({"run_id": t["run_id"]}))["status"], "stopping");

    let q1 = c.chk("train", json!({"dataset_id": "ds_5a1e", "epochs": 100}));
    let q2 = c.chk("train", json!({"dataset_id": "ds_5a1e", "epochs": 100}));
    let r = c.chk("reorder_run", json!({"run_id": q2["run_id"], "action": "top"}));
    assert_eq!(r, json!({"run_id": q2["run_id"], "status": "queued", "queue_position": 1}));
    assert_eq!(c.chk("run_status", json!({"run_id": q1["run_id"]}))["queue_position"], 2);
    assert_eq!(c.chk("reorder_run", json!({"run_id": q2["run_id"], "position": 2}))["queue_position"], 2);
    c.tool_error("reorder_run", json!({"run_id": "run_2b02", "action": "top"}), "run_not_queued");
    c.tool_error("reorder_run", json!({"run_id": q1["run_id"]}), "invalid_arguments");
    for q in [&q1, &q2] {
        c.chk("stop_run", json!({"run_id": q["run_id"]}));
    }

    c.chk("export", json!({"model_id": "m_31aa", "format": "folo-f16"}));
    let x = c.chk("export", json!({"model_id": "m_31aa", "format": "onnx", "half": true}));
    assert!(vs(&x["path"]).ends_with("f16.onnx"));
    c.tool_error(
        "export",
        json!({"model_id": "m_31aa", "format": "folo-f16", "decode": true}),
        "invalid_arguments",
    );
    c.tool_error("get_dataset", json!({"dataset_id": "nope"}), "dataset_not_found");

    let kept = c.chk("train", json!({"dataset_id": "ds_5a1e", "epochs": 100}));
    c.finish();
    let mut c = spawn_old(&["--server", url]);
    let st = c.ok("run_status", json!({"run_id": kept["run_id"]}));
    assert!(st["status"] == "queued" || st["status"] == "running", "{st}");
    c.finish();
}

#[test]
fn proxy_mode_sends_the_token() {
    const SECRET: &str = "mcp-s3cret";
    let mut srv = folo_cmd();
    srv.args(["serve", "--mock", "--port", "0", "--json"]).env("FOLO_TOKEN", SECRET);
    srv.env("RUST_LOG", "folo_server=debug,tower_http=trace");
    let (mut served, stderr) = spawn_serve(srv, DEFAULT_TIMEOUT, true);
    let mut stderr = stderr.unwrap();
    let log = std::thread::spawn(move || {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut stderr, &mut s).unwrap();
        s
    });
    assert!(served.listening["token"] == true && !served.first_line.contains(SECRET));

    let mut c = spawn_old(&["--server", &served.url, "--token", SECRET]);
    assert_eq!(c.ok("list_datasets", json!({}))["total"], 3);
    c.finish();
    let mut c = spawn_old(&["--server", &served.url]);
    assert!(vs(&c.tool_error("list_datasets", json!({}), "unauthorized")["hint"]).contains("--token"));
    c.finish();

    let _ = served.child.kill();
    let _ = served.child.wait();
    let log = log.join().unwrap();
    assert!(log.contains("/api/datasets") && !log.contains(SECRET), "{log}");

    let mut cmd = folo_cmd();
    cmd.args(["serve", "--mock", "--port", "0", "--token", ""]).stdout(Stdio::null()).stderr(Stdio::null());
    assert_eq!(cmd.status().unwrap().code(), Some(2));
}
