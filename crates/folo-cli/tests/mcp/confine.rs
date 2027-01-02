//! `--read-only` and `--confine`: hidden and refused tools, paths outside the data dir, and what a dataset reads.

use base64::Engine as _;
use serde_json::{Value, json};

use super::harness::{
    Client, DirLink, s, spawn_confined, spawn_data, spawn_old, spawn_serve_with, tiny_coco_json, tmp_dir,
    varr, vs, vstr, write_files, write_rgb, yolo_files,
};

#[rustfmt::skip]
const READ_ONLY_TOOLS: [&str; 32] = [
    "folo_info", "list_datasets", "get_dataset", "list_dataset_issues", "list_dataset_images",
    "audit_dataset", "list_models", "run_status", "list_runs", "val", "predict", "predict_batch",
    "profile_model", "compare_runs", "cloud_connections", "cloud_offers", "cloud_instances", "list_label_jobs",
    "label_status", "list_label_images", "view_label_image", "bench_catalog", "list_benchmarks",
    "get_benchmark", "bench_entry", "compare_bench_entries", "world_datasets", "world_runs",
    "world_models", "world_rollout", "inspect_omni_model", "check_omni_dataset_compat",
];

fn assert_hidden_id(c: &mut Client, id: &str, alias: &str) {
    let typo = format!("{}_x", &id[..id.len().saturating_sub(1)]);
    for probe in [typo.as_str(), alias] {
        let e = c.tool_error("get_dataset", json!({"dataset_id": probe}), "dataset_not_found").to_string();
        assert!(!e.contains(id) && !e.contains("did you mean"), "{e}");
    }
}

#[test]
fn read_only_hides_and_rejects_mutating_tools() {
    let mut c = spawn_old(&["--mock", "--read-only"]);
    c.check_tools(&READ_ONLY_TOOLS);
    let env_seed = json!({"model_id": "wm_arena", "init": {"kind": "env_seed", "env": "arena"}});
    c.tool_errors(&[
        ("train", json!({"dataset_id": "ds_5a1e"}), "read_only"),
        ("create_synthetic_dataset", json!({"name": "x"}), "read_only"),
        ("register_dataset", json!({"path": "."}), "read_only"),
        ("stop_run", json!({"run_id": "run_3c02"}), "read_only"),
        ("reorder_run", json!({"run_id": "run_3c02", "action": "top"}), "read_only"),
        ("export", json!({"model_id": "m_31aa", "format": "onnx"}), "read_only"),
        ("cloud_terminate", json!({"instance_id": "ci_3c01"}), "read_only"),
        ("create_label_job", json!({"name": "x", "classes": ["a"]}), "read_only"),
        ("start_labeling", json!({"job_id": "lb_1", "agent": "claude"}), "read_only"),
        ("set_label_boxes", json!({"job_id": "lb_1", "image_id": "1", "boxes": []}), "read_only"),
        ("export_label_dataset", json!({"job_id": "lb_1"}), "read_only"),
        ("create_benchmark", json!({"name": "x", "dataset_id": "ds_5a1e"}), "read_only"),
        ("delete_benchmark", json!({"benchmark_id": "bn_1"}), "read_only"),
        ("start_bench_entry", json!({"benchmark_id": "bn_1", "model_id": "m_31aa"}), "read_only"),
        ("stop_bench_entry", json!({"benchmark_id": "bn_1", "entry_id": "be_1"}), "read_only"),
        ("world_synth", json!({"env": "arena", "name": "x"}), "read_only"),
        ("world_train", json!({"dataset_id": "wds_arena"}), "read_only"),
        ("world_eval", json!({"model_id": "wm_arena"}), "read_only"),
        ("world_session_open", env_seed, "read_only"),
        ("world_step", json!({"session_id": "ws_1", "action": 0}), "read_only"),
    ]);
    assert_eq!(c.ok0("folo_info")["read_only"], true);
    let prompts = c.res0("prompts/list");
    assert!(varr(&prompts["prompts"]).len() == 1 && prompts["prompts"][0]["name"] == "diagnose_run");
    c.rpc_errors(&[
        ("tools/call", json!({"name": "trani", "arguments": {}}), -32602, None, Some("train")),
        (
            "tools/call",
            json!({"name": "predcit", "arguments": {}}),
            -32602,
            Some("did you mean `predict`?"),
            None,
        ),
        (
            "prompts/get",
            json!({"name": "label_folders", "arguments": {}}),
            -32602,
            None,
            Some("did you mean"),
        ),
    ]);
    c.finish();
}

#[test]
fn confine_blocks_outside_paths_yaml_escapes_links_and_persisted_indexes() {
    let root = tmp_dir("confine-all");
    let (data, outside, honest) = (root.join("data"), root.join("outside"), root.join("data/honest"));
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(root.join("outside.jpg"), b"x").unwrap();
    let ood = "path_outside_data_dir";

    // 1. Mock confine rejects outside paths & disables bench.
    let mut mc = spawn_old(&["--mock", "--confine", "--data-dir", s(&data)]);
    mc.tool_errors(&[
        ("predict", json!({"model_id": "m_31aa", "image_path": root.join("outside.jpg")}), ood),
        ("predict", json!({"model_id": "m_31aa", "image_path": "../outside.jpg"}), ood),
        ("predict_batch", json!({"model_id": "m_31aa", "glob": "../*.jpg"}), ood),
        ("register_dataset", json!({"path": root.path()}), ood),
        ("create_label_job", json!({"name": "x", "classes": ["a"], "paths": [root.path()]}), ood),
        ("create_label_job", json!({"job_id": "lb_1", "paths": ["../outside.jpg"]}), ood),
        ("create_benchmark", json!({"name": "x", "dataset_id": "ds_5a1e"}), "not_supported"),
        ("bench_catalog", json!({}), "not_supported"),
    ]);
    mc.finish();

    // 2. Real confined store blocks YAML/list escapes, symlinks, post-registration tamper, and bench auto-open.
    yolo_files(&outside);
    yolo_files(&honest);
    let slash = |p: &std::path::Path| p.to_string_lossy().replace('\\', "/");
    write_files(
        &root,
        &[("list.txt", b"images/train/a.jpg\n"), ("secret,list.txt", b"../honest/images/train/a.jpg\n")],
    );
    let bench_canary = data.join("bench/bn_unfinished");
    std::fs::create_dir_all(&bench_canary).unwrap();

    let mut c = spawn_confined(&data);
    c.tool_error("list_benchmarks", json!({}), "not_supported");
    let sneaky =
        format!("path: {}\ntrain: images/train\nval: images/train\nnames: [thing]\n", slash(&outside));
    let far = format!("train: {}\nnames: [thing]\n", slash(&root.join("list.txt")));
    let listed_txt = format!("{}\n", slash(&outside.join("images/train/a.jpg")));
    for (dir_name, file_name, yaml, extra, want_err) in [
        ("sneaky", "data.yaml", sneaky.as_str(), None, ood),
        (
            "listed",
            "data.yaml",
            "train: train.txt\nval: train.txt\nnames: [thing]\n",
            Some(("train.txt", listed_txt.as_str())),
            ood,
        ),
        ("far", "data.yaml", far.as_str(), None, ood),
        ("comma", "data.yaml", "train: ../../secret,list.txt\nnames: [thing]\n", None, ood),
        ("indented", "data.yaml", "  train: ../../list.txt\nnames: [thing]\n", None, "invalid_dataset"),
        ("tabbed", "data.yaml", "train:\t../../list.txt\nnames: [thing]\n", None, ood),
        ("escaped", "data.yaml", "train: \"../../l\\u0069st.txt\"\nnames: [thing]\n", None, ood),
        ("alt", "dataset.yml", "train: ../../list.txt\nnames: [thing]\n", None, ood),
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
        c.tool_error("register_dataset", json!({"path": "linked"}), ood);
    }

    let mapped = data.join("mapped");
    yolo_files(&mapped);
    std::fs::write(
        mapped.join("data.yaml"),
        "train: images/train\nval: images/train\nnames: {0: cat, 1: dog}\n",
    )
    .unwrap();
    let mapped_id = vstr(&c.ok("register_dataset", json!({"path": "mapped"}))["id"]);
    let od = slash(&outside.join("images/train"));
    std::fs::write(mapped.join("data.yaml"), format!("train: {od}\nval: {od}\nnames: [cat]\n")).unwrap();
    let after = c.call("list_dataset_images", json!({"dataset_id": mapped_id}));
    if after["isError"] == true {
        assert_eq!(serde_json::from_str::<Value>(vs(&after["content"][0]["text"])).unwrap()["code"], ood);
    } else {
        let outside_bytes = std::fs::read(outside.join("images/train/a.jpg")).unwrap();
        for im in varr(&after["structuredContent"]["items"]) {
            let r = c.request("resources/read", json!({"uri": format!("folo://datasets/{mapped_id}/images/{}?size=original", vs(&im["image_id"]))}));
            if let Some(blob) = r["result"]["contents"][0]["blob"].as_str() {
                assert_ne!(base64::engine::general_purpose::STANDARD.decode(blob).unwrap(), outside_bytes);
            }
        }
    }
    assert_hidden_id(&mut c, &mapped_id, "mapped");

    let honest_id = c.register_id("honest");
    let img_id = vstr(&c.ok("list_dataset_images", json!({"dataset_id": honest_id}))["items"][0]["image_id"]);
    assert_eq!(c.read(&format!("folo://datasets/{honest_id}/images/{img_id}"))["mimeType"], "image/jpeg");
    c.finish();
    assert!(bench_canary.is_dir());

    // 3. Previously registered outside/linked datasets (COCO annotations + YOLO labels) are hidden when confined.
    let (coco_ds, ann) = (data.join("coco"), root.join("outside-ann"));
    write_rgb(&coco_ds.join("images/a.jpg"), 32, 24, [9, 9, 9]);
    write_files(&ann, &[("instances_train.json", &tiny_coco_json("secretcat", 32, 24, [1, 1, 5, 5]))]);
    let _coco_link = DirLink::new(&ann, coco_ds.join("annotations"));
    let (y_ds, out_labels) = (data.join("yolo"), root.join("outside-labels"));
    write_rgb(&y_ds.join("images/train/a.jpg"), 32, 24, [9, 9, 9]);
    write_files(&out_labels, &[("train/a.txt", b"0 0.5 0.5 0.25 0.25\n")]);
    let _yolo_link = DirLink::new(&out_labels, y_ds.join("labels"));

    let mut uc = spawn_data(&data);
    let out_id = uc.register_id(&outside);
    let cid = uc.register_id("coco");
    let yid = uc.register_id("yolo");
    uc.finish();

    let mut cc = spawn_confined(&data);
    let list = cc.ok0("list_datasets");
    assert_eq!(super::harness::vmap_str(&list["items"], "id"), [honest_id]);
    assert!(!list.to_string().contains("secretcat"));
    cc.tool_errors(&[
        ("get_dataset", json!({"dataset_id": out_id}), ood),
        ("get_dataset", json!({"dataset_id": yid}), ood),
    ]);
    let cr = cc.call("get_dataset", json!({"dataset_id": cid}));
    assert!(cr["isError"] == true && !cr.to_string().contains("secretcat"));
    assert_hidden_id(&mut cc, &out_id, "outside");
    assert!(!cc.res0("resources/list")["resources"].to_string().contains(&out_id));
    cc.finish();
}

#[test]
fn confine_labels_yaml_root_coco_sidecars_and_proxy_synth() {
    // 1. Confined store under an `images/` data dir rejects external sibling `../labels`, allows beside-image
    //    labels, respects `path:` in data.yaml, and ignores COCO sidecars.
    let root = tmp_dir("confine-labels-root");
    let (data, bad_ds, good_ds, nested_ds) =
        (root.join("images"), root.join("images/bad"), root.join("images/good"), root.join("images/nested"));
    write_rgb(&bad_ds.join("a.jpg"), 8, 8, [1, 2, 3]);
    write_rgb(&good_ds.join("a.jpg"), 8, 8, [1, 2, 3]);
    write_rgb(&nested_ds.join("sub/a.jpg"), 8, 8, [1, 2, 3]);
    write_rgb(&data.join("coco/train/a.jpg"), 8, 8, [2, 3, 4]);
    let coco_doc = tiny_coco_json("box", 8, 8, [1, 1, 4, 4]);
    write_files(
        &root,
        &[
            ("images/bad/list.txt", b"a.jpg\n"),
            ("images/bad/data.yaml", b"train: list.txt\nnames: [secret]\n"),
            ("labels/bad/a.txt", b"0 0.5 0.5 0.9 0.9\n"),
            ("images/good/a.txt", b"0 0.5 0.5 0.4 0.4\n"),
            ("images/good/list.txt", b"a.jpg\n"),
            ("images/good/data.yaml", b"train: list.txt\nnames: [box]\n"),
            ("images/nested/sub/a.txt", b"0 0.5 0.5 0.4 0.4\n"),
            ("images/nested/sub/list.txt", b"a.jpg\n"),
            ("images/nested/data.yaml", b"path: sub\ntrain: list.txt\nnames: [box]\n"),
            ("labels/nested/a.txt", b"0 0.5 0.5 0.9 0.9\n"),
            ("images/coco/annotations/instances_train.json", &coco_doc),
            ("labels/coco/train/a.txt", b"0 0.5 0.5 0.9 0.9\n"),
        ],
    );
    #[cfg(unix)]
    {
        std::fs::write(root.join("outside.txt"), "0 0.5 0.5 0.9 0.9\n").unwrap();
        std::os::unix::fs::symlink(root.join("outside.txt"), data.join("coco/train/a.txt")).unwrap();
    }

    let mut c = spawn_confined(&data);
    c.tool_error("register_dataset", json!({"path": "bad"}), "path_outside_data_dir");
    for path in ["good", "nested/data.yaml", "coco"] {
        let id = c.register_id(path);
        let page = c.ok("list_dataset_images", json!({"dataset_id": id, "include_boxes": true}));
        assert!(page["total"] == 1 && varr(&page["items"][0]["boxes"]).len() == 1, "{path}");
    }
    c.finish();

    // 2. Confined proxy refuses synthetic dataset when server data dir is outside `--data-dir`.
    let (server_dir, other_dir) = (root.join("server"), root.join("other"));
    std::fs::create_dir_all(&server_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();
    let served = spawn_serve_with(
        &["--device", "cpu", "--port", "0", "--json", "--data-dir", s(&server_dir)],
        &[],
        false,
    );

    let mut c = spawn_old(&["--server", &served.url, "--confine", "--data-dir", s(&other_dir)]);
    assert!(
        vs(&c.tool_error(
            "create_synthetic_dataset",
            json!({"name": "blocked", "images": 4, "imgsz": 64}),
            "path_outside_data_dir"
        )["message"])
        .contains("outside")
    );
    c.finish();
    assert!(!server_dir.join("datasets").exists());

    let mut c = spawn_old(&["--server", &served.url, "--confine", "--data-dir", s(&server_dir)]);
    let id =
        vstr(&c.ok("create_synthetic_dataset", json!({"name": "allowed", "images": 4, "imgsz": 64}))["id"]);
    assert_eq!(c.ok("get_dataset", json!({"dataset_id": id}))["id"], id);
    c.finish();
}
