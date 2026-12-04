//! `--read-only` and `--confine`: hidden and refused tools, paths outside the data dir, and what a dataset reads.

use base64::Engine as _;
use serde_json::{Value, json};

use super::common::DEFAULT_TIMEOUT;
use super::harness::{
    DirLink, folo_cmd, s, spawn_old, spawn_serve, tmp_dir, varr, vs, vstr, write_files, write_rgb, yolo_files,
};

#[test]
fn read_only_hides_and_rejects_mutating_tools() {
    let mut c = spawn_old(&["--mock", "--read-only"]);
    c.check_tools(&[
        "folo_info",
        "list_datasets",
        "get_dataset",
        "list_dataset_issues",
        "list_dataset_images",
        "audit_dataset",
        "list_models",
        "run_status",
        "list_runs",
        "val",
        "predict",
        "predict_batch",
        "compare_runs",
        "cloud_connections",
        "cloud_offers",
        "cloud_instances",
        "list_label_jobs",
        "label_status",
        "list_label_images",
        "view_label_image",
        "bench_catalog",
        "list_benchmarks",
        "get_benchmark",
        "bench_entry",
        "compare_bench_entries",
        "world_datasets",
        "world_runs",
        "world_models",
        "world_rollout",
    ]);
    for (tool, args) in [
        ("train", json!({"dataset_id": "ds_5a1e"})),
        ("create_synthetic_dataset", json!({"name": "x"})),
        ("register_dataset", json!({"path": "."})),
        ("stop_run", json!({"run_id": "run_3c02"})),
        ("reorder_run", json!({"run_id": "run_3c02", "action": "top"})),
        ("export", json!({"model_id": "m_31aa", "format": "onnx"})),
        ("cloud_terminate", json!({"instance_id": "ci_3c01"})),
        ("create_label_job", json!({"name": "x", "classes": ["a"]})),
        ("start_labeling", json!({"job_id": "lb_1", "agent": "claude"})),
        ("set_label_boxes", json!({"job_id": "lb_1", "image_id": "1", "boxes": []})),
        ("export_label_dataset", json!({"job_id": "lb_1"})),
        ("create_benchmark", json!({"name": "x", "dataset_id": "ds_5a1e"})),
        ("delete_benchmark", json!({"benchmark_id": "bn_1"})),
        ("start_bench_entry", json!({"benchmark_id": "bn_1", "model_id": "m_31aa"})),
        ("stop_bench_entry", json!({"benchmark_id": "bn_1", "entry_id": "be_1"})),
        ("world_synth", json!({"env": "arena", "name": "x"})),
        ("world_train", json!({"dataset_id": "wds_arena"})),
        ("world_eval", json!({"model_id": "wm_arena"})),
        ("world_session_open", json!({"model_id": "wm_arena", "init": {"kind": "env_seed", "env": "arena"}})),
        ("world_step", json!({"session_id": "ws_1", "action": 0})),
    ] {
        c.tool_error(tool, args, "read_only");
    }
    assert_eq!(c.ok("folo_info", json!({}))["read_only"], true);
    let prompts = c.result("prompts/list", json!({}));
    assert!(varr(&prompts["prompts"]).len() == 1 && prompts["prompts"][0]["name"] == "diagnose_run");

    for (method, params, must_have, must_not) in [
        ("tools/call", json!({"name": "trani", "arguments": {}}), None, Some("train")),
        ("tools/call", json!({"name": "predcit", "arguments": {}}), Some("did you mean `predict`?"), None),
        ("prompts/get", json!({"name": "label_folders", "arguments": {}}), None, Some("did you mean")),
    ] {
        let r = c.request(method, params);
        let msg = vs(&r["error"]["message"]);
        assert_eq!(r["error"]["code"], -32602, "{r}");
        assert!(
            must_have.is_none_or(|m| msg.contains(m)) && must_not.is_none_or(|m| !msg.contains(m)),
            "{r}"
        );
    }
    c.finish();
}

#[test]
fn confine_rejects_paths_outside_the_data_dir() {
    let root = tmp_dir("confine");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(root.join("outside.jpg"), b"x").unwrap();
    let mut c = spawn_old(&["--mock", "--confine", "--data-dir", s(&data)]);
    let (out, rp) = (root.join("outside.jpg"), root.path());
    for (tool, args, code) in [
        ("predict", json!({"model_id": "m_31aa", "image_path": out}), "path_outside_data_dir"),
        ("predict", json!({"model_id": "m_31aa", "image_path": "../outside.jpg"}), "path_outside_data_dir"),
        ("predict_batch", json!({"model_id": "m_31aa", "glob": "../*.jpg"}), "path_outside_data_dir"),
        ("register_dataset", json!({"path": rp}), "path_outside_data_dir"),
        ("create_label_job", json!({"name": "x", "classes": ["a"], "paths": [rp]}), "path_outside_data_dir"),
        ("create_label_job", json!({"job_id": "lb_1", "paths": ["../outside.jpg"]}), "path_outside_data_dir"),
        ("create_benchmark", json!({"name": "x", "dataset_id": "ds_5a1e"}), "not_supported"),
        ("bench_catalog", json!({}), "not_supported"),
    ] {
        c.tool_error(tool, args, code);
    }
    c.finish();
}

#[test]
fn confine_checks_what_a_dataset_reads() {
    let root = tmp_dir("confine-ds");
    let (data, outside, honest) = (root.join("data"), root.join("outside"), root.join("data/honest"));
    yolo_files(&outside);
    yolo_files(&honest);
    let slash = |p: &std::path::Path| p.to_string_lossy().replace('\\', "/");
    write_files(
        &root,
        &[("list.txt", b"images/train/a.jpg\n"), ("secret,list.txt", b"../honest/images/train/a.jpg\n")],
    );

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);

    let sneaky =
        format!("path: {}\ntrain: images/train\nval: images/train\nnames: [thing]\n", slash(&outside));
    let far = format!("train: {}\nnames: [thing]\n", slash(&root.join("list.txt")));
    let listed = format!("{}\n", slash(&outside.join("images/train/a.jpg")));
    let out_err = "path_outside_data_dir";
    for (dir_name, file_name, yaml, extra, want_err) in [
        ("sneaky", "data.yaml", sneaky.as_str(), None, out_err),
        (
            "listed",
            "data.yaml",
            "train: train.txt\nval: train.txt\nnames: [thing]\n",
            Some(("train.txt", listed.as_str())),
            out_err,
        ),
        ("far", "data.yaml", far.as_str(), None, out_err),
        ("comma", "data.yaml", "train: ../../secret,list.txt\nnames: [thing]\n", None, out_err),
        ("indented", "data.yaml", "  train: ../../list.txt\nnames: [thing]\n", None, "invalid_dataset"),
        ("tabbed", "data.yaml", "train:\t../../list.txt\nnames: [thing]\n", None, out_err),
        ("escaped", "data.yaml", "train: \"../../l\\u0069st.txt\"\nnames: [thing]\n", None, out_err),
        ("alt", "dataset.yml", "train: ../../list.txt\nnames: [thing]\n", None, out_err),
    ] {
        let d = data.join(dir_name);
        if let Some((f, txt)) = extra {
            write_files(&d, &[(f, txt.as_bytes())]);
        }
        write_files(&d, &[(file_name, yaml.as_bytes())]);
        c.tool_error("register_dataset", json!({"path": dir_name}), want_err);
    }

    let linked = data.join("linked");
    std::fs::create_dir_all(linked.join("labels/train")).unwrap();
    {
        let _link = DirLink::new(&outside.join("images"), linked.join("images"));
        c.tool_error("register_dataset", json!({"path": "linked"}), out_err);
    }
    assert_eq!(c.ok("list_datasets", json!({}))["total"], 0);

    let mapped = data.join("mapped");
    yolo_files(&mapped);
    let y = "train: images/train\nval: images/train\nnames: {0: cat, 1: dog}\n";
    std::fs::write(mapped.join("data.yaml"), y).unwrap();
    let m = c.ok("register_dataset", json!({"path": "mapped"}));
    assert_eq!(m["classes"], json!(["cat", "dog"]));
    let mapped_id = vstr(&m["id"]);

    let od = slash(&outside.join("images/train"));
    std::fs::write(mapped.join("data.yaml"), format!("train: {od}\nval: {od}\nnames: [cat]\n")).unwrap();
    let after = c.call("list_dataset_images", json!({"dataset_id": mapped_id}));
    if after["isError"] == true {
        let e: Value = serde_json::from_str(vs(&after["content"][0]["text"])).unwrap();
        assert_eq!(e["code"], out_err, "{e}");
    } else {
        let outside_bytes = std::fs::read(outside.join("images/train/a.jpg")).unwrap();
        for im in varr(&after["structuredContent"]["items"]) {
            let u = format!("folo://datasets/{mapped_id}/images/{}?size=original", vs(&im["image_id"]));
            let r = c.request("resources/read", json!({"uri": u}));
            if let Some(blob) = r["result"]["contents"][0]["blob"].as_str() {
                assert_ne!(base64::engine::general_purpose::STANDARD.decode(blob).unwrap(), outside_bytes);
            }
        }
    }

    let mapped_typo = format!("{}_x", &mapped_id[..mapped_id.len().saturating_sub(1)]);
    for probe in [mapped_typo.as_str(), "mapped"] {
        let e = c.tool_error("get_dataset", json!({"dataset_id": probe}), "dataset_not_found").to_string();
        assert!(!e.contains(&mapped_id) && !e.contains("did you mean"), "{e}");
    }
    let res = c.request("resources/read", json!({"uri": format!("folo://datasets/{mapped_typo}")}));
    let rt = res.to_string();
    assert!(
        res["error"]["code"].is_i64() && !rt.contains(&mapped_id) && !rt.contains("did you mean"),
        "{rt}"
    );

    let id = vstr(&c.ok("register_dataset", json!({"path": "honest"}))["id"]);
    let img_id = vstr(&c.ok("list_dataset_images", json!({"dataset_id": id}))["items"][0]["image_id"]);
    assert_eq!(c.read(&format!("folo://datasets/{id}/images/{img_id}"))["mimeType"], "image/jpeg");
    c.finish();

    let mut c = spawn_old(&["--data-dir", s(&data)]);
    let out_id = vstr(&c.ok("register_dataset", json!({"path": outside}))["id"]);
    c.finish();

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    let list = c.ok("list_datasets", json!({}));
    assert_eq!(varr(&list["items"]).iter().map(|d| vstr(&d["id"])).collect::<Vec<_>>(), [id]);
    c.tool_error("get_dataset", json!({"dataset_id": out_id}), out_err);
    let out_typo = format!("{}_x", &out_id[..out_id.len().saturating_sub(1)]);
    for probe in [out_typo.as_str(), "outside"] {
        let e = c.tool_error("get_dataset", json!({"dataset_id": probe}), "dataset_not_found").to_string();
        assert!(!e.contains(&out_id) && !e.contains("did you mean"), "{e}");
    }
    c.tool_error("list_dataset_images", json!({"dataset_id": out_id}), out_err);
    c.read_err(&format!("folo://datasets/{out_id}/images/0"));
    assert!(!c.result("resources/list", json!({}))["resources"].to_string().contains(&out_id));
    c.finish();
}

#[test]
fn confine_rebuilds_persisted_indexes() {
    let root = tmp_dir("confine-coco");
    let (data, ds, ann) = (root.join("data"), root.join("data/coco"), root.join("outside-ann"));
    write_rgb(&ds.join("images/a.jpg"), 32, 24, [9, 9, 9]);
    let coco = json!({
        "images": [{"id": 1, "file_name": "a.jpg", "width": 32, "height": 24}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "secretcat"}]
    });
    write_files(&ann, &[("instances_train.json", coco.to_string().as_bytes())]);
    let _coco_link = DirLink::new(&ann, ds.join("annotations"));

    let (y, out_labels) = (data.join("yolo"), root.join("outside-labels"));
    write_rgb(&y.join("images/train/a.jpg"), 32, 24, [9, 9, 9]);
    write_files(&out_labels, &[("train/a.txt", b"0 0.5 0.5 0.25 0.25\n")]);
    let _yolo_link = DirLink::new(&out_labels, y.join("labels"));

    let mut c = spawn_old(&["--data-dir", s(&data)]);
    let reg = c.ok("register_dataset", json!({"path": "coco"}));
    let yreg = c.ok("register_dataset", json!({"path": "yolo"}));
    assert!(reg["classes"] == json!(["secretcat"]) && yreg["stats"]["boxes"] == 1);
    let (id, yid) = (vstr(&reg["id"]), vstr(&yreg["id"]));
    c.finish();

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    let list = c.ok("list_datasets", json!({}));
    assert!(!list.to_string().contains("secretcat") && list["total"] == 0);
    c.tool_error("get_dataset", json!({"dataset_id": yid}), "path_outside_data_dir");
    let r = c.call("get_dataset", json!({"dataset_id": id}));
    assert!(r["isError"] == true && !r.to_string().contains("secretcat"));
    c.finish();

    let mut c = spawn_old(&["--data-dir", s(&data)]);
    assert_eq!(c.ok("get_dataset", json!({"dataset_id": yid}))["stats"]["boxes"], 1);
    let d = c.ok("get_dataset", json!({"dataset_id": id}));
    assert_eq!(d["classes"], json!(["secretcat"]));
    assert_eq!(d["splits"]["train"].as_u64().unwrap() + d["splits"]["val"].as_u64().unwrap(), 1);
    c.finish();
}

#[test]
fn confine_keeps_yolo_labels_inside() {
    let root = tmp_dir("confine-labels");
    let (data, ds) = (root.join("images"), root.join("images/ds"));
    write_rgb(&ds.join("a.jpg"), 8, 8, [1, 2, 3]);
    write_files(
        &root,
        &[
            ("images/ds/list.txt", b"a.jpg\n"),
            ("images/ds/data.yaml", b"train: list.txt\nnames: [secret]\n"),
            ("labels/ds/a.txt", b"0 0.5 0.5 0.9 0.9\n"),
        ],
    );

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    c.tool_error("register_dataset", json!({"path": "ds"}), "path_outside_data_dir");
    c.finish();

    let mut c = spawn_old(&["--data-dir", s(&data)]);
    let id = vstr(&c.ok("register_dataset", json!({"path": "ds"}))["id"]);
    c.finish();

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    let a = json!({"dataset_id": id, "include_boxes": true});
    c.tool_error("list_dataset_images", a, "path_outside_data_dir");
    assert_eq!(c.ok("list_datasets", json!({}))["total"], 0);
    c.finish();
}

#[test]
fn confined_mcp_does_not_open_bench_folder_at_startup() {
    let data = folo_test_support::TestDir::new("mcp-confine-no-bench-open");
    let canary = data.join("bench/bn_unfinished");
    std::fs::create_dir_all(&canary).unwrap();
    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    c.tool_error("list_benchmarks", json!({}), "not_supported");
    c.finish();
    assert!(canary.is_dir());
}

#[test]
fn confined_mcp_allows_beside_image_labels_under_images_data_dir() {
    let root = folo_test_support::TestDir::new("mcp-confine-beside-labels");
    let (data, ds) = (root.join("images"), root.join("images/ds"));
    write_rgb(&ds.join("a.jpg"), 8, 8, [1, 2, 3]);
    write_files(
        &ds,
        &[
            ("a.txt", b"0 0.5 0.5 0.4 0.4\n"),
            ("list.txt", b"a.jpg\n"),
            ("data.yaml", b"train: list.txt\nnames: [box]\n"),
        ],
    );

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    let id = vstr(&c.ok("register_dataset", json!({"path": "ds"}))["id"]);
    let page = c.ok("list_dataset_images", json!({"dataset_id": id, "include_boxes": true}));
    assert!(page["total"] == 1 && varr(&page["items"][0]["boxes"]).len() == 1);
    c.finish();
}

#[test]
fn confined_mcp_uses_effective_yaml_root_and_ignores_coco_sidecars() {
    let root = folo_test_support::TestDir::new("mcp-confine-yaml-path-and-coco");
    let (data, ds) = (root.join("images"), root.join("images/ds"));
    let coco_doc = json!({
        "images": [{"id": 1, "file_name": "a.jpg", "width": 8, "height": 8}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 4, 4], "area": 16, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "box"}]
    });
    write_rgb(&ds.join("nested/a.jpg"), 8, 8, [1, 2, 3]);
    write_rgb(&data.join("coco/train/a.jpg"), 8, 8, [2, 3, 4]);
    write_files(
        &root,
        &[
            ("images/ds/nested/a.txt", b"0 0.5 0.5 0.4 0.4\n"),
            ("images/ds/nested/list.txt", b"a.jpg\n"),
            ("images/ds/data.yaml", b"path: nested\ntrain: list.txt\nnames: [box]\n"),
            ("labels/ds/a.txt", b"0 0.5 0.5 0.9 0.9\n"),
            ("images/coco/annotations/instances_train.json", coco_doc.to_string().as_bytes()),
            ("labels/coco/train/a.txt", b"0 0.5 0.5 0.9 0.9\n"),
        ],
    );
    #[cfg(unix)]
    {
        std::fs::write(root.join("outside.txt"), "0 0.5 0.5 0.9 0.9\n").unwrap();
        std::os::unix::fs::symlink(root.join("outside.txt"), data.join("coco/train/a.txt")).unwrap();
    }

    let mut c = spawn_old(&["--confine", "--data-dir", s(&data)]);
    for path in ["ds/data.yaml", "coco"] {
        let id = vstr(&c.ok("register_dataset", json!({"path": path}))["id"]);
        let page = c.ok("list_dataset_images", json!({"dataset_id": id, "include_boxes": true}));
        assert!(page["total"] == 1 && varr(&page["items"][0]["boxes"]).len() == 1, "{path}");
    }
    c.finish();
}

#[test]
fn confined_proxy_refuses_synthetic_dataset_outside_data_dir() {
    let root = folo_test_support::TestDir::new("mcp-confine-proxy-synth");
    let (server_dir, other_dir) = (root.join("server"), root.join("other"));
    std::fs::create_dir_all(&server_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();

    let mut srv = folo_cmd();
    srv.args(["serve", "--device", "cpu", "--port", "0", "--json", "--data-dir", s(&server_dir)])
        .env("RUST_LOG", "warn");
    let served = spawn_serve(srv, DEFAULT_TIMEOUT, false);

    let mut c = spawn_old(&["--server", &served.url, "--confine", "--data-dir", s(&other_dir)]);
    let a = json!({"name": "blocked", "images": 4, "imgsz": 64});
    let e = c.tool_error("create_synthetic_dataset", a, "path_outside_data_dir");
    assert!(vs(&e["message"]).contains("outside"));
    c.finish();

    let ds_list: Value = folo_client::Client::new(&served.url).get("/datasets").unwrap();
    assert!(varr(&ds_list["datasets"]).is_empty() && !server_dir.join("datasets").exists());

    let mut c = spawn_old(&["--server", &served.url, "--confine", "--data-dir", s(&server_dir)]);
    let a = json!({"name": "allowed", "images": 4, "imgsz": 64});
    let id = vstr(&c.ok("create_synthetic_dataset", a)["id"]);
    assert_eq!(c.ok("get_dataset", json!({"dataset_id": id}))["id"], id);
    assert_eq!(c.ok("list_datasets", json!({}))["total"], 1);
    c.finish();
}
