//! The harness: a JSON-RPC client over a spawned `folo mcp`, schema checks, and helpers for test folders.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{ChildStdin, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use folo_test_support::{ChildGuard, TestDir};
use serde_json::{Value, json};

pub(super) use super::common::{
    DEFAULT_TIMEOUT, DirLink, Served, assert_match, folo_cmd, s, save_tiny_model, spawn_serve, varr, vs,
    vstr, wait_exit_within, write_files, write_rgb,
};

pub(super) const NEW: &str = "2026-07-28";
pub(super) const OLD: &str = "2025-11-25";

const EXIT_DEADLINE: Duration = Duration::from_secs(300);
const TOTAL_BYTES: usize = 144 * 1024;
const BENCH_BYTES: usize = 13 * 1024;
const WORLD_BYTES: usize = 19 * 1024;

pub(super) type RpcErrCase<'a> = (&'a str, Value, i64, Option<&'a str>, Option<&'a str>);

pub(super) struct Client {
    child: ChildGuard,
    pub(super) stdin: ChildStdin,
    rx: Receiver<Value>,
    lines: Arc<Mutex<Vec<String>>>,
    reader: std::thread::JoinHandle<()>,
    pub(super) notes: Vec<Value>,
    pub(super) schemas: HashMap<String, Value>,
    next_id: u64,
    pub(super) inline: Option<&'static str>,
}

pub(super) fn spawn(args: &[&str], inline: Option<&'static str>) -> Client {
    spawn_with_weights(args, inline, &folo_test_support::root().join("folo-mcp-test-no-weights"))
}

pub(super) fn spawn_old(args: &[&str]) -> Client {
    let mut c = spawn(args, None);
    c.init_old();
    c
}

pub(super) fn spawn_data(dir: &Path) -> Client {
    spawn_old(&["--data-dir", s(dir)])
}

pub(super) fn spawn_cpu(dir: &Path) -> Client {
    spawn_old(&["--data-dir", s(dir), "--device", "cpu"])
}

pub(super) fn spawn_confined(dir: &Path) -> Client {
    spawn_old(&["--confine", "--data-dir", s(dir)])
}

pub(super) fn spawn_weights_old(args: &[&str], weights: &Path) -> Client {
    let mut c = spawn_with_weights(args, None, weights);
    c.init_old();
    c
}

pub(super) fn spawn_with_weights(args: &[&str], inline: Option<&'static str>, weights: &Path) -> Client {
    let mut cmd = folo_cmd();
    cmd.arg("mcp")
        .args(args)
        .envs([("RUST_LOG", "warn"), ("FOLO_GPU_BACKEND", "webgpu"), ("FOLO_DATASET_RECHECK_MS", "0")])
        .env("FOLO_WEIGHTS_DIR", weights)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child: ChildGuard = cmd.spawn().unwrap().into();
    let (stdout, stdin) = (child.stdout.take().unwrap(), child.stdin.take().unwrap());
    let (lines, (tx, rx)) = (Arc::new(Mutex::new(Vec::new())), channel());
    let seen = lines.clone();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            seen.lock().unwrap().push(line.clone());
            if let Ok(v) = serde_json::from_str::<Value>(&line)
                && tx.send(v).is_err()
            {
                break;
            }
        }
    });
    Client { child, stdin, rx, lines, reader, notes: vec![], schemas: HashMap::new(), next_id: 1, inline }
}

pub(super) fn spawn_serve_with(args: &[&str], envs: &[(&str, &str)], capture_stderr: bool) -> Served {
    let mut srv = folo_cmd();
    srv.arg("serve").args(args).env("RUST_LOG", "warn");
    for &(k, v) in envs {
        srv.env(k, v);
    }
    spawn_serve(srv, DEFAULT_TIMEOUT, capture_stderr)
}

impl Client {
    pub(super) fn send(&mut self, v: &Value) {
        writeln!(self.stdin, "{}", serde_json::to_string(v).unwrap()).unwrap();
        self.stdin.flush().unwrap();
    }

    pub(super) fn start(&mut self, method: &str, mut params: Value, mut meta: Value) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        if let Some(v) = self.inline {
            if meta.get("io.modelcontextprotocol/protocolVersion").is_none() {
                meta["io.modelcontextprotocol/protocolVersion"] = json!(v);
            }
            meta["io.modelcontextprotocol/clientCapabilities"] = json!({});
            meta["io.modelcontextprotocol/clientInfo"] = json!({"name": "folo-test", "version": "1"});
        }
        if meta.as_object().is_some_and(|m| !m.is_empty()) {
            params["_meta"] = meta;
        }
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        id
    }

    fn recv(&mut self, deadline: Instant) -> Value {
        match self.rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(v) => v,
            Err(RecvTimeoutError::Timeout) => panic!("timed out; stdout: {:#?}", self.lines.lock().unwrap()),
            Err(RecvTimeoutError::Disconnected) => {
                panic!("server exited; stdout: {:#?}", self.lines.lock().unwrap())
            }
        }
    }

    fn wait_msg(&mut self, secs: u64, pred: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            let v = self.recv(deadline);
            if pred(&v) {
                return v;
            }
            if v.get("method").is_some() && v.get("id").is_none() {
                self.notes.push(v);
            }
        }
    }

    pub(super) fn response(&mut self, id: u64) -> Value {
        self.wait_msg(30, |v| v.get("id") == Some(&json!(id)) && v.get("method").is_none())
    }

    pub(super) fn invalid_request_error(&mut self) -> Value {
        self.wait_msg(10, |v| v.get("error").is_some() && v.get("id").is_none_or(Value::is_null))
    }

    pub(super) fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.start(method, params, json!({}));
        self.response(id)
    }

    pub(super) fn result(&mut self, method: &str, params: Value) -> Value {
        let r = self.request(method, params);
        assert!(r.get("error").is_none(), "{method} failed: {r}");
        r["result"].clone()
    }

    pub(super) fn res0(&mut self, method: &str) -> Value {
        self.result(method, json!({}))
    }

    pub(super) fn read(&mut self, uri: &str) -> Value {
        self.result("resources/read", json!({"uri": uri}))["contents"][0].clone()
    }

    pub(super) fn read_json(&mut self, uri: &str) -> Value {
        let c = self.read(uri);
        assert_eq!(c["mimeType"], "application/json", "{uri}: {c}");
        serde_json::from_str(vs(&c["text"])).unwrap()
    }

    pub(super) fn read_jpeg(&mut self, uri: &str) -> Vec<u8> {
        let c = self.read(uri);
        assert_eq!(c["mimeType"], "image/jpeg", "{uri}: {c}");
        base64::engine::general_purpose::STANDARD.decode(vs(&c["blob"])).unwrap()
    }

    pub(super) fn read_err(&mut self, uri: &str) -> Value {
        let r = self.request("resources/read", json!({"uri": uri}));
        assert!(r["error"]["code"].is_i64(), "{uri}: {r}");
        r["error"].clone()
    }

    pub(super) fn call(&mut self, name: &str, args: Value) -> Value {
        self.result("tools/call", json!({"name": name, "arguments": args}))
    }

    pub(super) fn ok(&mut self, name: &str, args: Value) -> Value {
        let r = self.call(name, args.clone());
        assert_ne!(r["isError"], json!(true), "{name} {args} failed: {r}");
        let content = varr(&r["content"]);
        assert!(content[0]["type"] == "text" && vs(&content[0]["text"]).len() < 400);
        assert!(serde_json::to_vec(&r["structuredContent"]).unwrap().len() <= 32 * 1024, "{name} > 32 KB");
        r["structuredContent"].clone()
    }

    pub(super) fn ok0(&mut self, name: &str) -> Value {
        self.ok(name, json!({}))
    }

    pub(super) fn chk(&mut self, name: &str, args: Value) -> Value {
        let v = self.ok(name, args);
        validate(&self.schemas[name], &v, name);
        v
    }

    pub(super) fn chk0(&mut self, name: &str) -> Value {
        self.chk(name, json!({}))
    }

    pub(super) fn tool_error(&mut self, name: &str, args: Value, code: &str) -> Value {
        let r = self.call(name, args.clone());
        assert!(r["isError"] == json!(true) && r.get("structuredContent").is_none(), "{name} {args}: {r}");
        let content = varr(&r["content"]);
        assert_eq!(content.len(), 1);
        let e: Value = serde_json::from_str(vs(&content[0]["text"])).unwrap();
        assert!(e["code"] == code && e["message"].is_string() && e.get("hint").is_some(), "{e}");
        e
    }

    pub(super) fn tool_errors(&mut self, cases: &[(&str, Value, &str)]) {
        for (tool, args, code) in cases {
            self.tool_error(tool, args.clone(), code);
        }
    }

    pub(super) fn rpc_errors(&mut self, cases: &[RpcErrCase<'_>]) {
        for (method, params, code, must_have, must_not) in cases {
            let r = self.request(method, params.clone());
            let msg = vs(&r["error"]["message"]);
            assert_eq!(r["error"]["code"], *code, "{r}");
            assert!(
                must_have.is_none_or(|m| msg.contains(m)) && must_not.is_none_or(|m| !msg.contains(m)),
                "{r}"
            );
        }
    }

    pub(super) fn register_id(&mut self, path: impl serde::Serialize) -> String {
        vstr(&self.ok("register_dataset", json!({"path": path}))["id"])
    }

    pub(super) fn synth_ds(&mut self, name: &str, images: u64, classes: &[&str], seed: u64) -> Value {
        self.chk(
            "create_synthetic_dataset",
            json!({"name": name, "images": images, "imgsz": 64, "classes": classes, "seed": seed}),
        )
    }

    pub(super) fn call_with_progress(&mut self, name: &str, args: Value, token: Value) -> (Value, Vec<f64>) {
        let id = self.start(
            "tools/call",
            json!({"name": name, "arguments": args}),
            json!({"progressToken": token}),
        );
        let r = self.response(id)["result"].clone();
        assert_ne!(r["isError"], json!(true), "{name} failed: {r}");
        let vals = self
            .notes
            .iter()
            .filter(|n| n["method"] == "notifications/progress" && n["params"]["progressToken"] == token)
            .map(|n| n["params"]["progress"].as_f64().unwrap())
            .collect();
        self.notes.retain(|n| n["method"] != "notifications/progress");
        validate(&self.schemas[name], &r["structuredContent"], name);
        (r, vals)
    }

    pub(super) fn notification(&mut self, timeout: Duration, pred: impl Fn(&Value) -> bool) -> Value {
        if let Some(i) = self.notes.iter().position(&pred) {
            return self.notes.remove(i);
        }
        let deadline = Instant::now() + timeout;
        loop {
            let v = self.recv(deadline);
            if v.get("id").is_none() {
                if pred(&v) {
                    return v;
                }
                self.notes.push(v);
            }
        }
    }

    pub(super) fn check_tools(&mut self, expected: &[&str]) {
        let res = self.result("tools/list", json!({}));
        let tools = varr(&res["tools"]);
        let names: Vec<&str> = tools.iter().map(|t| vs(&t["name"])).collect();
        assert_eq!(names, expected);
        let share = |part: &str| -> usize {
            tools
                .iter()
                .filter(|t| vs(&t["name"]).contains(part))
                .map(|t| serde_json::to_vec(t).unwrap().len())
                .sum()
        };
        let (bytes, label, bench, world) =
            (serde_json::to_vec(tools).unwrap().len(), share("label"), share("bench"), share("world"));
        assert!(
            bytes < TOTAL_BYTES && label < 14 * 1024 && bench < BENCH_BYTES && world < WORLD_BYTES,
            "{bytes}/{label}/{bench}/{world}"
        );
        self.schemas.clear();
        for t in tools {
            assert!(vs(&t["description"]).len() > 20 && t["inputSchema"]["additionalProperties"] == false);
            assert!(!t.to_string().contains("0.009999999776482582"), "f32 noise in {}", t["name"]);
            for key in ["inputSchema", "outputSchema"] {
                assert_eq!(t[key]["type"], "object", "{} {key}", t["name"]);
                jsonschema::validator_for(&t[key]).unwrap_or_else(|e| panic!("{} {key}: {e}", t["name"]));
            }
            self.schemas.insert(vstr(&t["name"]), t["outputSchema"].clone());
        }
        if let Some(train) = tools.iter().find(|t| t["name"] == "train") {
            let input = jsonschema::validator_for(&train["inputSchema"]).unwrap();
            assert!(input.is_valid(&json!({"dataset_id": "ds_1", "epochs": 2})));
            assert!(input.is_valid(&json!({"resume_run_id": "run_1"})));
            assert!(
                !input.is_valid(&json!({"epochs": 2})) && !input.is_valid(&json!({"resume_run_id": null}))
            );
            assert!(train["inputSchema"]["properties"]["resume_run_id"].is_object());
            assert_eq!(train["annotations"]["readOnlyHint"], false);
        }
    }

    pub(super) fn init_old(&mut self) {
        self.result(
            "initialize",
            json!({"protocolVersion": OLD, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}),
        );
    }

    pub(super) fn finish(mut self) {
        drop(self.stdin);
        assert!(wait_exit_within(&mut self.child, EXIT_DEADLINE).is_some(), "folo mcp did not exit");
        self.reader.join().unwrap();
        for line in self.lines.lock().unwrap().iter() {
            let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("not JSON ({e}): {line}"));
            let is_res = v.get("id").is_some() && (v.get("result").is_some() || v.get("error").is_some());
            assert!(v["jsonrpc"] == "2.0" && (is_res || v.get("method").is_some()) && !line.contains('\n'));
        }
    }
}

pub(super) fn validate(schema: &Value, instance: &Value, what: &str) {
    let v = jsonschema::validator_for(schema).unwrap_or_else(|e| panic!("{what}: bad schema: {e}"));
    if let Err(e) = v.validate(instance) {
        panic!("{what}: result does not match outputSchema: {e}\n{instance}");
    }
}

pub(super) fn tmp_dir(name: &str) -> TestDir {
    TestDir::new(&format!("mcp-test-{name}"))
}

#[rustfmt::skip]
pub(super) const ALL_TOOLS: [&str; 57] = [
    "folo_info", "list_datasets", "get_dataset", "list_dataset_issues", "list_dataset_images",
    "register_dataset", "create_synthetic_dataset", "audit_dataset", "merge_datasets", "filter_dataset",
    "dataset_export", "list_models", "train", "run_status", "list_runs", "stop_run", "reorder_run", "val",
    "predict", "predict_batch", "profile_model", "export", "compare_runs", "cloud_connections", "cloud_offers",
    "cloud_instances", "cloud_terminate", "list_label_jobs", "create_label_job", "start_labeling",
    "stop_labeling", "label_status", "list_label_images", "view_label_image", "set_label_boxes",
    "review_label_images", "export_label_dataset", "bench_catalog", "list_benchmarks", "get_benchmark",
    "create_benchmark", "delete_benchmark", "start_bench_entry", "bench_entry", "stop_bench_entry",
    "compare_bench_entries", "world_synth", "world_datasets", "world_train", "world_runs", "world_eval",
    "world_models", "world_session_open", "world_step", "world_rollout",
    "inspect_omni_model", "check_omni_dataset_compat",
];

pub(super) fn yolo_files(dir: &Path) {
    write_rgb(&dir.join("images/train/a.jpg"), 32, 24, [200, 40, 40]);
    write_files(dir, &[("labels/train/a.txt", b"0 0.5 0.5 0.25 0.25\n")]);
}

pub(super) fn tiny_coco_json(category: &str, w: u32, h: u32, bbox: [u32; 4]) -> Vec<u8> {
    json!({
        "images": [{"id": 1, "file_name": "a.jpg", "width": w, "height": h}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0}],
        "categories": [{"id": 1, "name": category}]
    })
    .to_string()
    .into_bytes()
}
