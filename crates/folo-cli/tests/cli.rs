//! Runs the `folo` binary and checks the global conventions: JSON lines on stdout, stable exit codes.

mod common;

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::{
    Cli, DEFAULT_TIMEOUT, Served, assert_contains_all, assert_match, assert_mcp_mode, described_arg, folo,
    folo_cmd, folo_err, json_lines, mcp_folo_info, read_json, read_line_within, run_cmd, run_cmd_json, s,
    serve_cmd, varr, vs, vu, wait_exit_within,
};
use folo_test_support::{ChildGuard, TestDir};
use serde_json::{Value, json};

fn serve_bg(args: &[&str], cwd: Option<&std::path::Path>, clear_token: bool) -> Served {
    serve_cmd(args, &[("FOLO_GPU_BACKEND", "webgpu")], cwd, clear_token, false)
}

#[test]
fn describe_json_is_one_object() {
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(["describe", "--json"]));
    assert_eq!((code, lines.len()), (0, 1), "{stderr}");
    assert!(lines[0]["name"] == "folo" && varr(&lines[0]["commands"]).len() >= 10);

    let ((ch, sh, _), (cj, sj, _)) = (folo(&["describe", "train"]), folo(&["describe", "train", "--json"]));
    assert!(ch == 0 && cj == 0 && sh.lines().count() > 10 && sj.lines().count() == 1);
    let (vh, vj): (Value, Value) = (serde_json::from_str(&sh).unwrap(), serde_json::from_str(&sj).unwrap());
    assert_eq!(vh, vj);
    let model = described_arg(&vj, "model");
    assert_match(model, json!({"aliases": ["--arch"], "conflicts_with": ["--weights"]}));
    let device_help = vs(&described_arg(&vj, "device")["help"]);
    assert_contains_all(device_help, &["gpu:0,1", "gpu:all"]);
    let grp =
        json!([{"name": "input", "required": true, "exclusive": false, "args": ["--data", "--resume"]}]);
    assert_eq!(vj["groups"], grp);
}

#[test]
fn train_multi_gpu_device_validation_and_missing_gpus() {
    let t = Cli::new("train-multi-gpu-device").env("FOLO_GPU_BACKEND", "webgpu");
    let (code, _, stderr) = t.run("dataset synth @synth --images 6 --imgsz 64 --classes circle,square");
    assert_eq!(code, 0, "{stderr}");

    // Syntax / duplicate / mixed device errors exit 2 (`invalid_config`).
    for bad in ["gpu:0,0", "cpu,gpu:0", "gpu:0,", "gpu:all,0"] {
        t.err_msg(2, "invalid_config", bad, &format!("train --data @synth --device {bad} --epochs 1"));
    }
    // Missing hardware GPUs with `gpu:all` or `gpu:0,1` exit 3 (`device_not_found`).
    for missing in ["gpu:all", "gpu:0,1"] {
        t.err_msg(
            3,
            "device_not_found",
            "gpu:0",
            &format!("train --data @synth --device {missing} --epochs 1"),
        );
    }

    // CLI resumes a library-saved 2-worker CPU swarm checkpoint (`device = "cpu"`, `swarm_size = 2`).
    let synth_dir = t.join("synth");
    let loaded = folo_data::open(&synth_dir).unwrap();
    let train_data = folo_vision::TrainData {
        train: std::sync::Arc::new(loaded.split(folo_data::Split::Train).clone()),
        val: std::sync::Arc::new(loaded.split(folo_data::Split::Val).clone()),
        classes: loaded.classes.clone(),
    };
    let cfg = folo_vision::TrainConfig {
        arch: "folo-n".into(),
        dataset: folo_api::json::path(&synth_dir),
        imgsz: 64,
        batch: 2,
        nbs: 2,
        epochs: 2,
        workers: 0,
        device: "cpu".into(),
        augment: folo_data::AugmentConfig::none(),
        ..folo_vision::TrainConfig::default()
    };
    struct StopAfter(u32);
    impl folo_vision::train::EpochHook for StopAfter {
        fn pauses(&mut self, epoch: u32) -> bool {
            epoch == self.0
        }
        fn pause(&mut self, _: u32, stop: &std::sync::atomic::AtomicBool) {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let swarm_run_dir = t.join("cpu-swarm-run");
    let part = folo_vision::train_local_swarm(
        cfg,
        vec![folo_core::Device::Cpu, folo_core::Device::Cpu],
        train_data,
        folo_vision::TrainOptions {
            run_dir: Some(swarm_run_dir.clone()),
            after_epoch: Some(Box::new(StopAfter(1))),
            ..folo_vision::TrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!((part.status, part.epochs_completed), (folo_api::RunStatus::Stopped, 1));
    let saved = std::fs::read(swarm_run_dir.join("weights/last.folo")).unwrap();
    let copy = |name: &str, bytes: &[u8]| {
        let weights = t.join(name).join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        std::fs::write(weights.join("last.folo"), bytes).unwrap();
    };
    copy("auto-swarm-run", &saved);
    // `--device auto` without a GPU also continues all workers on the CPU, and says so.
    for (args, note) in [("@cpu-swarm-run", false), ("@auto-swarm-run", true)] {
        let device = if note { " --device auto" } else { "" };
        let (code, lines, stderr) = t.run(&format!("train --resume {args}/weights/last.folo{device}"));
        assert_eq!(code, 0, "{stderr}");
        let done = lines.iter().rfind(|v| v["event"] == "done").expect("done record");
        assert_eq!(done["status"], "completed");
        assert_eq!(done["epochs_completed"], 2);
        assert_eq!(stderr.contains("with 2 workers on the CPU"), note, "{stderr}");
    }

    // A corrupt worker count is refused before anything is sized by it.
    let mut corrupt = saved;
    let key = b"swarm_size";
    let at = corrupt.windows(key.len()).position(|w| w == key).expect("swarm_size in the checkpoint");
    let digit = at + corrupt[at..].iter().position(|b| *b == b'2').unwrap();
    assert!(digit - at < key.len() + 5);
    corrupt[digit] = b'9';
    copy("corrupt-swarm-run", &corrupt);
    t.err_msg(1, "invalid_weights", "swarm_size is 9", "train --resume @corrupt-swarm-run/weights/last.folo");

    // A file cut short while it was copied is named, with what to do.
    copy("cut-run", &corrupt[..corrupt.len() / 2]);
    let e = t.err(1, "invalid_weights", "train --resume @cut-run/weights/last.folo");
    for part in ["cut-run/weights/last.folo is damaged, incomplete or not a checkpoint", "copy it again"] {
        assert!(vs(&e["message"]).contains(part), "{e}");
    }

    // A dataset that is no longer where the run found it: the hint names the option for its new place.
    corrupt[digit] = b'2';
    copy("moved-data-run", &corrupt);
    std::fs::rename(&synth_dir, t.join("moved")).unwrap();
    let e = t.err(3, "dataset_not_found", "train --resume @moved-data-run/weights/last.folo");
    assert!(vs(&e["hint"]).contains("--data"), "{e}");
}

#[test]
fn doctor_json() {
    let (code, stdout, stderr) = folo(&["doctor", "--json"]);
    assert_eq!(code, 0, "{stderr}");
    let v = &json_lines(&stdout)[0];
    assert!(vu(&v["cpu"]["threads"]) >= 1 && vu(&v["memory"]["total_bytes"]) > 0);
    assert!(["avx2", "avx_vnni", "neon", "int8_fast"].iter().all(|k| v["cpu"]["simd"][k].is_boolean()));
    for k in ["data_dir", "weights_dir", "cache_dir"] {
        let p = vs(&v["paths"][k]);
        assert!(!p.is_empty() && !p.contains('\\'), "paths.{k}={p}");
    }
    assert!(v["paths"]["cache_enabled"].is_boolean() && v["web_dist"]["exists"].is_boolean());
    assert!(v["gpu_detection"] == "wgpu" && v["gpu_selected"].is_object());
    for g in varr(&v["gpus"]) {
        assert!(g["name"].is_string() && g["backend"].is_string() && g["shader_f16"].is_boolean());
        assert!(g["memory_bytes"].is_u64());
    }
    let c = &v["capabilities"];
    assert!(c["device"].is_string() && c["shader_f16"].is_boolean());
    assert!(c["tensor_cores"]["available"].is_boolean() && c["amp"]["available"].is_boolean());
    assert_eq!(c["amp"]["available"].as_bool().unwrap(), c["amp"]["reason"].is_null());
    assert_eq!(c["tensor_cores"]["enabled"].as_bool().unwrap(), c["tensor_cores"]["reason"].is_null());
    if let Some(tc) =
        v["gpu_selected"]["tensor_cores"].as_str().filter(|s| c["device"] != "cpu" && *s != "on")
    {
        assert_eq!(c["tensor_cores"]["reason"], tc);
    }
    assert_contains_all(&stderr, &["amp ", "cpu", "simd", "data ", "weights ", "cache ", "gpu"]);

    let (code, stdout, _) = folo(&["--version"]);
    let line = stdout.trim();
    let rest = line.strip_prefix(&format!("folo {} (", env!("CARGO_PKG_VERSION"))).expect(line);
    let (sha, date) = rest.strip_suffix(')').and_then(|r| r.split_once(' ')).expect(line);
    let d: Vec<&str> = date.split('-').collect();
    let ok_sha = sha == "unknown" || (sha.len() == 12 && sha.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(code == 0 && ok_sha, "{line}");
    assert!(d.iter().map(|p| p.len()).eq([4, 2, 2]) && d.iter().all(|p| p.parse::<u32>().is_ok()), "{line}");
    assert_match(v, json!({"git_sha": sha, "build_date": date}));
}

/// On the adapters of this machine: none at all, GPUs, or only a software one such as llvmpipe and WARP.
#[test]
fn auto_takes_a_software_adapter_only_on_request() {
    let doctor = |adapter: &str| {
        let (code, mut lines, text) =
            run_cmd_json(folo_cmd().args(["doctor", "--json"]).env("FOLO_GPU_ADAPTER", adapter));
        assert_eq!(code, 0, "{text}");
        (lines.remove(0), text)
    };
    // A blank value asks for nothing.
    let (v, text) = doctor(" ");
    let (picked, gpus) = (&v["gpu_selected"], varr(&v["gpus"]));
    let is_software = |g: &Value| g["device_type"] == "Cpu";
    if picked["error"].is_null() {
        let software = gpus.iter().all(is_software);
        assert_eq!(picked["software"], software, "a GPU goes first: {v}");
        assert_eq!(v["capabilities"]["device"], if software { "cpu" } else { "gpu:0" }, "{v}");
        assert_eq!(text.contains("is a software adapter, so --device auto uses the CPU"), software, "{text}");
    } else {
        assert_eq!(v["capabilities"]["device"], "cpu", "{v}");
    }

    // A name that fits none is an error for `gpu`, and the CPU for `auto`.
    let (v, _) = doctor("no such adapter");
    assert!(v["gpu_selected"]["error"].is_string() && v["capabilities"]["device"] == "cpu", "{v}");

    let Some(software) = gpus.iter().find(|g| is_software(g)) else {
        return eprintln!("note: no software adapter on this machine to ask for");
    };
    let (v, text) = doctor(&software["index"].to_string());
    if v["gpu_selected"]["error"].is_null() {
        let want = json!({ "gpu_selected": { "index": software["index"], "software": true }, "capabilities": { "device": "gpu:0" } });
        assert_match(&v, want);
        assert!(text.contains("FOLO uses ["), "{text}");
    }
}

#[test]
fn doctor_reports_resolved_dirs_and_scalar_override() {
    let dir = TestDir::new("doctor-paths");
    let (home, data, weights) = (dir.join("home"), dir.join("data"), dir.join("weights"));
    use folo_api::json::path as jp;

    let mut c = folo_cmd();
    c.current_dir(&dir).args(["doctor", "--json"]).env("FOLO_GPU_BACKEND", "webgpu").env("FOLO_HOME", &home);
    c.env("FOLO_DATA_DIR", &data).env("FOLO_WEIGHTS_DIR", &weights).env("FOLO_CACHE_DIR", "rel-cache");
    let (code, lines, stderr) = run_cmd_json(c.env("FOLO_Q8_SCALAR", "1"));
    assert!(code == 0 && stderr.contains("FOLO_Q8_SCALAR") && stderr.contains("FOLO_NO_CACHE"), "{stderr}");
    assert_eq!(lines[0]["cpu"]["simd"]["int8_fast"], false);
    let want = json!({"data_dir": jp(&data), "weights_dir": jp(&weights), "cache_dir": jp(dir.join("rel-cache")), "cache_enabled": false});
    assert_match(&lines[0]["paths"], want);

    let mut c = Command::new(env!("CARGO_BIN_EXE_folo"));
    c.args(["doctor", "--json"]).env("FOLO_GPU_BACKEND", "webgpu").env("FOLO_HOME", &home);
    c.env("FOLO_NO_CACHE", "0");
    for k in ["FOLO_DATA_DIR", "FOLO_WEIGHTS_DIR", "FOLO_CACHE_DIR"] {
        c.env_remove(k);
    }
    let (code, lines, stderr) = run_cmd_json(&mut c);
    assert!(code == 0 && !stderr.contains("FOLO_NO_CACHE"), "{stderr}");
    let want = json!({"data_dir": jp(&home), "weights_dir": jp(home.join("weights")), "cache_dir": jp(home.join("cache")), "cache_enabled": true});
    assert_match(&lines[0]["paths"], want);
}

#[test]
fn doctor_reports_folo_wasm_in_the_web_dir() {
    let t = Cli::new("doctor-wasm").env("FOLO_GPU_BACKEND", "webgpu");
    std::fs::create_dir_all(t.join("folo-wasm")).unwrap();
    let report = || {
        let (code, mut lines, stderr) = t.run("doctor --web-dir @.");
        assert_eq!(code, 0, "{stderr}");
        (lines.remove(0), stderr)
    };
    let (v, stderr) = report();
    assert_match(&v, json!({"web_source": "dir", "web_dist": {"folo_wasm": false}, "web_folo_wasm": false}));
    assert!(!vs(&v["web_dist"]["path"]).contains('\\') && v["web_embedded"]["folo_wasm"].is_boolean());
    assert!(stderr.contains("no folo-wasm"));

    std::fs::write(t.join("folo-wasm/folo_wasm.js"), "").unwrap();
    std::fs::write(t.join("folo-wasm/folo_wasm_bg.wasm"), "").unwrap();
    assert_match(&report().0, json!({"web_dist": {"folo_wasm": true}, "web_folo_wasm": false}));

    std::fs::write(t.join("index.html"), "<!doctype html>").unwrap();
    let (v, stderr) = report();
    assert_match(&v, json!({"web_dist": {"folo_wasm": true}, "web_folo_wasm": true}));
    assert!(stderr.contains("can run models in the browser"));
}

#[test]
fn usage_errors_hints_and_help() {
    let t = Cli::bare();
    assert!(vs(&t.usage("bench")["message"]).contains("run, status"));
    t.usage("no-such-command");
    assert_eq!((folo(&["serve", "--port", "nope"]).0, folo(&["train"]).0), (2, 2));
    let (code, stdout, _) = folo(&["--help"]);
    assert!(code == 0 && stdout.contains("serve"));

    for spec in [
        "val --model none.folo --data none --fusion dfl --fusion-iou NaN",
        "val --model none.folo --data none --fusion-iou 1.5",
        "predict --model none.folo a.jpg --fusion vote --fusion-iou=-0.1",
    ] {
        t.err_msg(2, "usage", "--fusion-iou", spec);
    }
    for (spec, want) in [("dataset stats", "<PATH>"), ("train", "--data"), ("predict a.jpg", "--model")] {
        let e = t.usage(spec);
        let msg = vs(&e["message"]);
        assert!(msg.contains(want) && !msg.contains('\n') && !msg.contains("Usage:"), "{spec}: {msg}");
    }
    let e = t.usage("train --batc 2");
    assert_contains_all(
        vs(&e["hint"]),
        &["`--batch`", "`folo train --help`", "`folo describe train --json`"],
    );
}

#[test]
fn missing_files_exit_3() {
    for (args, code, run) in [
        (&["train", "--data", "no/such/dataset", "--json"][..], "dataset_not_found"),
        (&["val", "--model", "no/such.folo", "--data", "d", "--json"], "model_not_found"),
        (&["predict", "--model", "no/such.folo", "a.jpg", "--json"], "model_not_found"),
        (&["export", "--model", "no/such.folo", "--json"], "model_not_found"),
        (&["train", "--resume", "no/such/last.folo", "--json"], "path_not_found"),
    ]
    .map(|(a, c)| (a, c, std::thread::spawn(move || folo(a))))
    {
        let (exit, stdout, stderr) = run.join().unwrap();
        let got = json_lines(&stdout).last().unwrap()["error"]["code"].clone();
        assert_eq!((exit, got), (3, json!(code)), "{args:?}: {stderr}");
    }
}

#[test]
fn predict_save_overlapping_a_source_is_a_usage_error() {
    let dir = TestDir::new("cli-predict-save");
    std::fs::create_dir_all(dir.join("photos/out")).unwrap();
    std::fs::create_dir_all(dir.join("photos/sub")).unwrap();
    std::fs::write(dir.join("photos/a.jpg"), b"x").unwrap();
    let ls =
        |p: &str| std::fs::read_dir(dir.join(p)).unwrap().map(|e| e.unwrap().file_name()).collect::<Vec<_>>();
    let before = (ls("."), ls("photos"));
    let absolute = dir.join("photos/annotated");
    let mut refused = vec![
        ("photos", "photos/annotated"),
        ("photos", "photos/out"),
        ("photos", "photos/sub/deep/new"),
        ("photos", "photos"),
        ("photos", "./photos/annotated"),
        ("photos", "photos/sub/../annotated"),
        ("photos", "scratch/../photos/out"),
        ("photos", s(&absolute)),
        ("photos/sub", "photos"),
        ("photos/a.jpg", "photos"),
    ];
    if cfg!(windows) {
        refused.push(("photos", "PHOTOS/annotated"));
    }
    let predict = |args: &[&str]| {
        let (code, mut lines, _) = run_cmd_json(folo_cmd().current_dir(&dir).args(args));
        (code, lines.pop().unwrap())
    };
    for (src, save) in refused {
        let (code, last) = predict(&["predict", "--json", "--model", "none.folo", src, "--save", save]);
        assert!(
            code == 2 && last["error"]["code"] == "usage" && vs(&last["error"]["message"]).contains("--save")
        );
    }
    assert_eq!((ls("."), ls("photos")), before);
    for save in ["annotated", "photos-annotated", "photos/new/../../out"] {
        let (code, last) = predict(&["predict", "--json", "--model", "none.folo", "photos", "--save", save]);
        assert_eq!((code, last["error"]["code"].as_str()), (3, Some("model_not_found")));
    }
    let base = ["predict", "--json", "--model", "none.folo", "missing", "photos"];
    let ((c1, v1), (c2, v2)) = (predict(&base), predict(&[&base[..], &["--save", "photos/out"]].concat()));
    assert_eq!((c1, v1["error"]["code"].as_str()), (3, Some("model_not_found")));
    assert_eq!((c2, v2["error"]["code"].as_str()), (3, Some("model_not_found")));
}

#[test]
fn data_dir_that_is_a_file_is_a_usage_error() {
    let dir = TestDir::new("cli-data-dir-file");
    let file = dir.join("not-a-dir");
    std::fs::write(&file, b"x").unwrap();
    let file = s(&file);
    let (code, stdout, stderr) = run_cmd(folo_cmd().args(["mcp", "--data-dir", file]).stdin(Stdio::null()));
    assert!(code == 2 && stdout.is_empty() && stderr.contains("--data-dir"), "{stderr}");
    for args in [
        &["cloud", "instances", "--json", "--data-dir", file][..],
        &["serve", "--json", "--port", "0", "--data-dir", file],
    ] {
        let mut c = folo_cmd();
        c.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child: ChildGuard = c.spawn().unwrap().into();
        let line = read_line_within(child.stdout.take().unwrap(), Duration::from_secs(10));
        let v: Value = serde_json::from_str(&line).unwrap();
        let code = wait_exit_within(&mut child, Duration::from_secs(10)).and_then(|s| s.code());
        assert!(v["error"]["code"] == "usage" && vs(&v["error"]["message"]).contains("--data-dir"));
        assert_eq!(code, Some(2));
    }
}

#[test]
fn a_data_dir_has_one_owner_whatever_the_working_directory() {
    let (a, b) = (TestDir::new("cli-owner-a"), TestDir::new("cli-owner-b"));
    let data = a.join("data");
    let served = serve_bg(&["--json", "--port", "0", "--data-dir", "data"], Some(&a), false);
    let reported_str = vs(&served.listening["data_dir"]);
    let reported = std::path::PathBuf::from(reported_str);
    assert!(!reported_str.contains('\\') && reported.is_absolute());
    assert_eq!(std::fs::canonicalize(&reported).unwrap(), std::fs::canonicalize(&data).unwrap());

    let mut c = folo_cmd();
    c.args(["--json", "serve", "--port", "0", "--data-dir", s(&data)]).current_dir(&*b);
    let (code, lines, _) = run_cmd_json(c.env("FOLO_GPU_BACKEND", "webgpu").stdin(Stdio::null()));
    assert_eq!(code, 1);
    assert_match(&lines[0], json!({"event": "data_dir_in_use", "url": served.url}));

    let mut mcp = folo_cmd();
    mcp.args(["mcp", "--data-dir", s(&data)]).current_dir(&*b).env("FOLO_GPU_BACKEND", "webgpu");
    assert_mcp_mode(&mcp_folo_info(mcp, DEFAULT_TIMEOUT), "proxy");
}

#[test]
fn mcp_auto_proxies_through_a_wildcard_serve_json_record() {
    let dir = TestDir::new("serve-wildcard-record");
    let served = serve_bg(&["--json", "--port", "0", "--data-dir", s(&dir)], None, true);
    let port = served.url.rsplit(':').next().unwrap();

    let cl = folo_client::Client::with_timeouts(&served.url, Duration::from_secs(5), Duration::from_secs(60));
    cl.get::<Value>("/system").unwrap();
    assert_eq!(read_json::<Value>(&dir.join("serve.json"))["url"], format!("http://127.0.0.1:{port}"));

    let wild = json!({"url": format!("http://0.0.0.0:{port}"), "pid": 1});
    std::fs::write(dir.join("serve.json"), serde_json::to_vec(&wild).unwrap()).unwrap();
    let mut c = folo_cmd();
    c.args(["--json", "serve", "--port", "0", "--data-dir", s(&dir)]).env("FOLO_GPU_BACKEND", "webgpu");
    c.env_remove("FOLO_TOKEN").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut second: ChildGuard = c.spawn().unwrap().into();
    let first_line = read_line_within(second.stdout.take().unwrap(), DEFAULT_TIMEOUT);
    assert_eq!(wait_exit_within(&mut second, DEFAULT_TIMEOUT).and_then(|s| s.code()), Some(1));
    let got: Value = serde_json::from_str(&first_line).unwrap();
    assert_match(&got, json!({"event": "data_dir_in_use", "url": format!("http://127.0.0.1:{port}")}));

    let mut mcp = folo_cmd();
    mcp.args(["mcp", "--data-dir", s(&dir)]).env("FOLO_GPU_BACKEND", "webgpu").env_remove("FOLO_TOKEN");
    assert_mcp_mode(&mcp_folo_info(mcp, DEFAULT_TIMEOUT), "proxy");
}

#[test]
fn mcp_errors_stay_off_stdout_with_json() {
    for (flags, want) in [
        ("mcp --json --server ftp://example.com", "--server"),
        ("mcp --json --extra", "--extra"),
        ("--json mcp --extra", "--extra"),
        ("mcp --extra --json", "--extra"),
        ("mcp --json --server", "--server"),
        ("--json --json mcp", "--json"),
        ("--json=true mcp --json", "--json"),
    ] {
        let (code, stdout, stderr) = run_cmd(folo_cmd().args(flags.split_whitespace()).stdin(Stdio::null()));
        assert!(code == 2 && stdout.is_empty() && stderr.contains(want), "{flags}: {stderr}");
    }
    #[cfg(windows)]
    let flag = <std::ffi::OsString as std::os::windows::ffi::OsStringExt>::from_wide(
        &"--x".encode_utf16().chain([0xD800]).collect::<Vec<_>>(),
    );
    #[cfg(unix)]
    let flag = <std::ffi::OsString as std::os::unix::ffi::OsStringExt>::from_vec(b"--x\xFF".to_vec());
    let out = folo_cmd().arg(flag).args(["mcp", "--json"]).stdin(Stdio::null()).output().unwrap();
    assert!(out.status.code() == Some(2) && out.stdout.is_empty());

    for flags in
        ["--json serve --extra", "--json -- mcp", "predict mcp --json --bad", "mcpp --json", "--json"]
    {
        folo_err(&flags.split_whitespace().collect::<Vec<_>>(), 2, "usage");
    }
}

#[test]
fn serve_mock_prints_the_url_as_json() {
    let served = serve_bg(&["--mock", "--port", "0", "--json", "--web-dir", "does/not/exist"], None, false);
    let bind = served.url.trim_start_matches("http://");
    assert_match(&served.listening, json!({"mock": true, "web_ready": false, "bind": bind}));
    assert!(served.url.starts_with("http://127.0.0.1:"));
}

#[test]
fn serve_refuses_foreign_hosts_on_loopback() {
    let served =
        serve_bg(&["--mock", "--port", "0", "--json", "--allow-host", "folo.tunnel.example"], None, false);
    let addr = served.url.trim_start_matches("http://");
    let status = |host: &str| {
        let mut st = std::net::TcpStream::connect(addr).unwrap();
        write!(st, "GET /api/health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").unwrap();
        let mut res = String::new();
        st.read_to_string(&mut res).unwrap();
        res.split(' ').nth(1).unwrap_or("").to_owned()
    };
    assert_eq!(status(addr), "200");
    assert_eq!((status("folo.tunnel.example"), status("evil.example")), ("200".into(), "403".into()));
    drop(served);
    let (code, stdout, _) = folo(&["describe", "serve", "--json"]);
    assert!(code == 0 && (stdout.contains("\"allow-host\"") || stdout.contains("--allow-host")));
}

#[test]
fn serve_bind_errors_distinguish_occupied_port_from_bad_host() {
    let t = Cli::bare();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().port();
    let e1 = t.err(1, "bind_failed", &format!("serve --mock --host 127.0.0.1 --port {port}"));
    drop(busy);
    assert!(vs(&e1["hint"]).contains("--port") && !vs(&e1["hint"]).contains("--host"));

    let e2 = folo_err(&["serve", "--mock", "--host", "bad host", "--port", "0", "--json"], 1, "bind_failed");
    assert!(vs(&e2["hint"]).contains("resolve --host") && !vs(&e2["hint"]).contains("--port"));

    if std::net::TcpListener::bind("203.0.113.1:0").is_err() {
        let e3 = t.err(1, "bind_failed", "serve --mock --host 203.0.113.1 --port 0");
        assert!(vs(&e3["hint"]).contains("--host") && !vs(&e3["hint"]).contains("--port"));
    }
}

#[test]
fn folo_server_env_fallback_and_precedence() {
    let (dir, other) = (TestDir::new("cli-folo-server-env"), TestDir::new("cli-folo-server-env-other"));
    let served = serve_bg(&["--json", "--port", "0", "--data-dir", s(&dir)], None, true);
    let url = served.url.as_str();

    for (args, key) in [(&["bench", "catalog", "--json"][..], "axes"), (&["label", "jobs", "--json"], "jobs")]
    {
        let mut c = folo_cmd();
        c.args(args).env("FOLO_SERVER", url).env("FOLO_DATA_DIR", other.path()).env_remove("FOLO_TOKEN");
        let (code, lines, stderr) = run_cmd_json(&mut c);
        assert!(code == 0 && lines[0].get(key).is_some(), "{args:?}: {stderr}");
    }
    for args in
        [&["bench", "catalog", "--server", url, "--json"][..], &["label", "jobs", "--server", url, "--json"]]
    {
        let mut c = folo_cmd();
        c.args(args).env("FOLO_SERVER", "ftp://wrong.invalid").env_remove("FOLO_TOKEN");
        assert_eq!(run_cmd(&mut c).0, 0);
    }

    for (extra, env_val, want_mode) in [
        (&[][..], Some(url), "proxy"),
        (&["--server", url], Some("ftp://wrong.invalid"), "proxy"),
        (&[], None, "embedded"),
    ] {
        let mut mcp = folo_cmd();
        mcp.arg("mcp").args(extra).env("FOLO_DATA_DIR", other.path()).env("FOLO_GPU_BACKEND", "webgpu");
        mcp.env_remove("FOLO_TOKEN");
        if let Some(v) = env_val {
            mcp.env("FOLO_SERVER", v);
        }
        assert_mcp_mode(&mcp_folo_info(mcp, DEFAULT_TIMEOUT), want_mode);
    }

    for (flags, env_val) in [
        ("bench catalog --json", ""),
        ("bench catalog --json", "ftp://bad.invalid"),
        ("label jobs --json", ""),
        ("label jobs --json", "ftp://bad.invalid"),
        ("mcp", ""),
        ("mcp", "ftp://bad.invalid"),
        ("mcp --mock", url),
    ] {
        let mut c = folo_cmd();
        c.args(flags.split_whitespace()).env("FOLO_SERVER", env_val).stdin(Stdio::null());
        assert_eq!(run_cmd(&mut c).0, 2, "{flags}");
    }
}

#[test]
fn describe_and_help_expose_validated_numeric_bounds() {
    let t = Cli::bare();
    let e = t.bad("predict --model absent.folo x.png --conf 1.1");
    assert!(vs(&e["hint"]).contains("folo describe predict --json"));
    let (unit, ge1) = (json!({"minimum": 0.0, "maximum": 1.0}), json!({"minimum": 1}));
    let iou_alpha = json!({"minimum": 0.0, "exclusive_maximum": 1.0});
    let edge_frac = json!({"exclusive_minimum": 0.0, "maximum": 1.0});
    let img_cap = json!({"minimum": 32, "maximum": 8192, "multiple_of": 32});
    let img_min = json!({"minimum": 32, "multiple_of": 32});
    let inf = [
        ("conf", &unit),
        ("iou", &unit),
        ("iou_alpha", &iou_alpha),
        ("iou_rank_blend", &unit),
        ("edge_max_area_frac", &edge_frac),
    ];
    for (cmd, size, snippets) in [
        ("predict", &img_cap, &["[0..=1]", "[>= 1]", "[32..=8192, multiple of 32]"][..]),
        ("val", &img_min, &["[0..=1]", "[>= 1]", "[>= 32, multiple of 32]"]),
        ("export", &img_cap, &["[>= 1]", "[32..=8192, multiple of 32]"]),
    ] {
        let doc = t.ok(&format!("describe {cmd}"));
        let check =
            |name: &str, want: &Value| assert_eq!(&described_arg(&doc, name)["bounds"], want, "{cmd} {name}");
        check("imgsz", size);
        check("batch", &ge1);
        check("max_det", &ge1);
        if cmd != "export" {
            for (name, want) in inf {
                check(name, want);
            }
        }
        if cmd == "predict" {
            check("fusion_iou", &unit);
        }
        let (code, stdout, _) = folo(&[cmd, "--help"]);
        assert!(code == 0 && snippets.iter().all(|sn| stdout.contains(sn)), "{cmd} --help:\n{stdout}");
    }
}

#[test]
fn iou_alpha_iou_rank_blend_and_predict_batch_reject_invalid_values() {
    let t = Cli::new("cli-rank-table-args");
    let (v, p) = ("val --model none.folo --data none", "predict --model none.folo a.jpg");
    for base in [v, p] {
        for (needle, flags) in [
            ("--iou-alpha", "--iou-alpha=-0.1"),
            ("--iou-alpha", "--iou-alpha 1.0"),
            ("--iou-alpha", "--iou-alpha NaN"),
            ("--iou-rank-blend", "--iou-rank-blend=-0.1"),
            ("--iou-rank-blend", "--iou-rank-blend 1.5"),
            ("--iou-alpha 0.0", "--iou-rank-blend 0.25"),
            ("--iou-alpha 0.0", "--iou-alpha 0.25 --iou-rank-blend 0.25"),
            ("--score dfl-rank", "--score none --rank-table table.json"),
        ] {
            t.err_msg(2, "invalid_config", needle, &format!("{base} {flags}"));
        }
        for flags in ["--edge-max-area-frac 0.25", "--edge-table edges.json"] {
            t.err_msg(2, "usage", "--refine-edges", &format!("{base} {flags}"));
        }
    }
    for (needle, base, flags) in [
        ("--iou-alpha", v, "--iou-alpha 1.5"),
        ("--iou-rank-blend", v, "--iou-rank-blend NaN"),
        ("--batch", p, "--batch 0"),
        ("--auto-size", p, "--auto-size --batch 2"),
    ] {
        t.err_msg(2, "invalid_config", needle, &format!("{base} {flags}"));
    }
    for (base, values) in [(v, &["0", "-0.1", "1.5", "NaN"][..]), (p, &["0", "-0.2", "1.1"])] {
        for val in values {
            t.err_msg(
                2,
                "invalid_config",
                "--edge-max-area-frac",
                &format!("{base} --refine-edges --edge-max-area-frac {val}"),
            );
        }
    }
    for cmd in ["describe val", "describe predict"] {
        assert_eq!(described_arg(&t.ok(cmd), "edge_table")["requires"], json!(["--refine-edges"]));
    }

    std::fs::write(t.join("bad.json"), r#"{"num_features": 26}"#).unwrap();
    std::fs::write(t.join("edges.json"), folo_vision::LoadedEdgeTable::builtin().to_json_string().unwrap())
        .unwrap();
    for (exit, code, needle, base, flags) in [
        (3, "path_not_found", "--rank-table", v, "--score dfl-rank --rank-table @absent.json"),
        (2, "invalid_config", "--rank-table", p, "--score dfl-rank --rank-table @bad.json"),
        (3, "path_not_found", "--edge-table", v, "--refine-edges --edge-table @absent.json"),
        (2, "usage", "--edge-table", p, "--refine-edges --edge-table @."),
        (2, "invalid_config", "--edge-table", p, "--refine-edges --edge-table @bad.json"),
        (2, "usage", "--edge-table", v, "--refine-edges --edge-table @edges.json --save-json @edges.json"),
        (
            2,
            "usage",
            "--edge-table",
            v,
            "--refine-edges --edge-table @edges.json --save-thresholds @edges.json",
        ),
    ] {
        t.err_msg(exit, code, needle, &format!("{base} {flags}"));
    }
}
