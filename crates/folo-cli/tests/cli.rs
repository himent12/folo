//! Runs the `folo` binary and checks the global conventions: JSON lines on stdout, stable exit codes.

mod common;

use std::io::{Read, Write};
use std::time::Duration;

use common::{
    Cli, DEFAULT_TIMEOUT, Served, assert_contains_all, assert_match, assert_mcp_mode, folo_cmd, json_lines,
    mcp_folo_info, read_json, s, serve_cmd, varr, vs, vu,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

fn serve_bg(args: &[&str], cwd: Option<&std::path::Path>, clear_token: bool) -> Served {
    serve_cmd(args, &[("FOLO_GPU_BACKEND", "webgpu")], cwd, clear_token, false)
}

#[test]
fn describe_usage_exit_codes_and_predict_flag_validation() {
    let dir = TestDir::new("cli-flags");
    let t = Cli::at(dir.path()).cwd(dir.path());
    let doc = t.one("describe");
    assert!(doc["name"] == "folo" && varr(&doc["commands"]).len() >= 10);
    assert!(
        vs(&t.bad("predict --model absent.folo x.png --conf 1.1")["hint"])
            .contains("folo describe predict --json")
    );
    assert_contains_all(
        vs(&t.usage("train --batc 2")["hint"]),
        &["`--batch`", "`folo describe train --json`"],
    );
    t.errs(&[
        (3, "dataset_not_found", "train --data no/such/dataset"),
        (3, "model_not_found", "predict --model no/such.folo a.jpg"),
        (3, "path_not_found", "train --resume no/such/last.folo"),
    ]);

    // `--save` overlap validation.
    std::fs::create_dir_all(dir.join("photos/sub")).unwrap();
    std::fs::write(dir.join("photos/a.jpg"), b"x").unwrap();
    let p = t.sub("predict --model none.folo");
    for (src, save) in [("photos", "photos/annotated"), ("photos/a.jpg", "photos")] {
        p.err_msg(2, "usage", "--save", &format!("{src} --save {save}"));
    }
    p.err(3, "model_not_found", "photos --save annotated");
}

#[test]
fn train_multi_gpu_device_validation_and_swarm_resume() {
    let t = Cli::new("train-multi-gpu-device").env("FOLO_GPU_BACKEND", "webgpu");
    t.ok("dataset synth @synth --images 6 --imgsz 64 --classes circle,square");
    for bad in ["gpu:0,0", "cpu,gpu:0", "gpu:0,", "gpu:all,0"] {
        t.err_msg(2, "invalid_config", bad, &format!("train --data @synth --device {bad} --epochs 1"));
    }
    for missing in ["gpu:all", "gpu:0,1"] {
        t.err_msg(
            3,
            "device_not_found",
            "gpu:0",
            &format!("train --data @synth --device {missing} --epochs 1"),
        );
    }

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
        ..Default::default()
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
            ..Default::default()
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
    let (lines, stderr) = t.both("train --resume @cpu-swarm-run/weights/last.folo --device auto");
    assert_match(
        lines.iter().rfind(|v| v["event"] == "done").unwrap(),
        json!({"status": "completed", "epochs_completed": 2}),
    );
    assert!(stderr.contains("with 2 workers on the CPU"));

    let mut corrupt = saved;
    let at = corrupt.windows(10).position(|w| w == b"swarm_size").unwrap();
    let digit = at + corrupt[at..].iter().position(|b| *b == b'2').unwrap();
    corrupt[digit] = b'9';
    copy("corrupt-swarm-run", &corrupt);
    t.err_msg(1, "invalid_weights", "swarm_size is 9", "train --resume @corrupt-swarm-run/weights/last.folo");
}

#[test]
fn doctor_version_adapters_dirs_and_web_wasm() {
    let dir = TestDir::new("doctor-all");
    let t = Cli::bare();
    let (lines, stderr) = t.both("doctor");
    let v = &lines[0];
    assert!(
        vu(&v["cpu"]["threads"]) >= 1 && vu(&v["memory"]["total_bytes"]) > 0 && v["gpu_detection"] == "wgpu"
    );
    assert!(["avx2", "avx_vnni", "neon", "int8_fast"].iter().all(|k| v["cpu"]["simd"][k].is_boolean()));
    assert!(
        ["data_dir", "weights_dir", "cache_dir"]
            .iter()
            .all(|k| !vs(&v["paths"][k]).is_empty() && !vs(&v["paths"][k]).contains('\\'))
    );
    assert_eq!(
        v["capabilities"]["amp"]["available"].as_bool().unwrap(),
        v["capabilities"]["amp"]["reason"].is_null()
    );
    assert_contains_all(&stderr, &["amp ", "cpu", "simd", "data ", "weights ", "cache ", "gpu"]);

    let line = t.text("--version");
    let rest = line.trim().strip_prefix(&format!("folo {} (", env!("CARGO_PKG_VERSION"))).expect(&line);
    let (sha, date) = rest.strip_suffix(')').and_then(|r| r.split_once(' ')).expect(&line);
    assert!(sha == "unknown" || (sha.len() == 12 && sha.chars().all(|c| c.is_ascii_hexdigit())));
    assert_match(v, json!({"git_sha": sha, "build_date": date}));
    let bad_gpu = t.sub("").env("FOLO_GPU_ADAPTER", "no such adapter").both("doctor").0.remove(0);
    assert!(bad_gpu["gpu_selected"]["error"].is_string() && bad_gpu["capabilities"]["device"] == "cpu");

    use folo_api::json::path as jp;
    let (home, data, weights) = (dir.join("home"), dir.join("data"), dir.join("weights"));
    let base = Cli::at(&*dir).cwd(&*dir).env("FOLO_GPU_BACKEND", "webgpu").env("FOLO_HOME", s(&home));
    let (lines, stderr) = base
        .sub("")
        .env("FOLO_DATA_DIR", s(&data))
        .env("FOLO_WEIGHTS_DIR", s(&weights))
        .env("FOLO_CACHE_DIR", "rel-cache")
        .env("FOLO_Q8_SCALAR", "1")
        .both("doctor");
    assert!(stderr.contains("FOLO_Q8_SCALAR") && lines[0]["cpu"]["simd"]["int8_fast"] == false);
    assert_match(
        &lines[0]["paths"],
        json!({"data_dir": jp(&data), "weights_dir": jp(&weights), "cache_dir": jp(dir.join("rel-cache")), "cache_enabled": false}),
    );
    let (lines, stderr) = base
        .clean()
        .env("FOLO_NO_CACHE", "0")
        .env_remove("FOLO_WEIGHTS_DIR")
        .env_remove("FOLO_CACHE_DIR")
        .both("doctor");
    assert!(!stderr.contains("FOLO_NO_CACHE"));
    assert_match(
        &lines[0]["paths"],
        json!({"data_dir": jp(&home), "weights_dir": jp(home.join("weights")), "cache_dir": jp(home.join("cache")), "cache_enabled": true}),
    );

    let web = dir.join("web");
    std::fs::create_dir_all(web.join("folo-wasm")).unwrap();
    for f in ["folo-wasm/folo_wasm.js", "folo-wasm/folo_wasm_bg.wasm", "index.html"] {
        std::fs::write(web.join(f), "x").unwrap();
    }
    let (d2, err2) = Cli::at(&web).env("FOLO_GPU_BACKEND", "webgpu").both("doctor --web-dir @.");
    assert!(d2[0]["web_folo_wasm"] == true && err2.contains("can run models in the browser"));
}

#[test]
fn serve_ownership_allow_host_env_and_mcp_stdout_hygiene() {
    // 1. Mock serve `--allow-host`, bind errors, non-dir `--data-dir`, and MCP stdout hygiene.
    let mock_srv = serve_bg(
        &[
            "--mock",
            "--port",
            "0",
            "--json",
            "--web-dir",
            "does/not/exist",
            "--allow-host",
            "folo.tunnel.example",
        ],
        None,
        false,
    );
    let addr = mock_srv.url.trim_start_matches("http://");
    assert_match(&mock_srv.listening, json!({"mock": true, "web_ready": false, "bind": addr}));
    let status = |host: &str| {
        let mut st = std::net::TcpStream::connect(addr).unwrap();
        write!(st, "GET /api/health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").unwrap();
        let mut res = String::new();
        st.read_to_string(&mut res).unwrap();
        res.split(' ').nth(1).unwrap_or("").to_owned()
    };
    assert_eq!(
        (status(addr), status("folo.tunnel.example"), status("evil.example")),
        ("200".into(), "200".into(), "403".into())
    );
    drop(mock_srv);

    let (a, b) = (TestDir::new("cli-owner-a"), TestDir::new("cli-owner-b"));
    let t = Cli::at(&*a).timeout(Duration::from_secs(10));
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let e1 = t.err(
        1,
        "bind_failed",
        &format!("serve --mock --host 127.0.0.1 --port {}", busy.local_addr().unwrap().port()),
    );
    drop(busy);
    assert!(vs(&e1["hint"]).contains("--port") && !vs(&e1["hint"]).contains("--host"));
    assert!(
        vs(&t.err_extra(1, "bind_failed", "serve --mock --port 0", &["--host", "bad host"])["hint"])
            .contains("resolve --host")
    );
    std::fs::write(a.join("not-a-dir"), b"x").unwrap();
    let (code, stdout, stderr) = t.run_raw("mcp --data-dir @not-a-dir");
    assert!(code == 2 && stdout.is_empty() && stderr.contains("--data-dir"));
    for spec in ["cloud instances --data-dir @not-a-dir", "serve --port 0 --data-dir @not-a-dir"] {
        t.err_msg(2, "usage", "--data-dir", spec);
    }

    // 2. Data-dir ownership, wildcard serve.json proxy resolution, and `FOLO_SERVER` precedence.
    let data = a.join("data");
    let served = serve_bg(&["--json", "--port", "0", "--data-dir", "data"], Some(&a), true);
    let reported = vs(&served.listening["data_dir"]);
    assert!(
        !reported.contains('\\')
            && std::fs::canonicalize(reported).unwrap() == std::fs::canonicalize(&data).unwrap()
    );

    let in_b = Cli::at(&*a).cwd(&*b).env("FOLO_GPU_BACKEND", "webgpu").env_remove("FOLO_TOKEN");
    let (code, lines, _) = in_b.run("serve --port 0 --data-dir @data");
    assert!(code == 1 && lines[0]["event"] == "data_dir_in_use" && lines[0]["url"] == served.url);
    assert_mcp_mode(&mcp_folo_info(in_b.cmd("mcp --data-dir @data", false), DEFAULT_TIMEOUT), "proxy");

    let port = served.url.rsplit(':').next().unwrap();
    folo_client::Client::with_timeouts(&served.url, Duration::from_secs(5), Duration::from_secs(60))
        .get::<Value>("/system")
        .unwrap();
    assert_eq!(read_json::<Value>(&data.join("serve.json"))["url"], format!("http://127.0.0.1:{port}"));
    std::fs::write(
        data.join("serve.json"),
        serde_json::to_vec(&json!({"url": format!("http://0.0.0.0:{port}"), "pid": 1})).unwrap(),
    )
    .unwrap();
    assert_match(
        &in_b.run("serve --port 0 --data-dir @data").1[0],
        json!({"event": "data_dir_in_use", "url": format!("http://127.0.0.1:{port}")}),
    );
    assert_mcp_mode(&mcp_folo_info(in_b.cmd("mcp --data-dir @data", false), DEFAULT_TIMEOUT), "proxy");

    let url = served.url.as_str();
    assert!(
        Cli::bare()
            .env("FOLO_SERVER", url)
            .env("FOLO_DATA_DIR", s(&b))
            .env_remove("FOLO_TOKEN")
            .one("bench catalog")
            .get("axes")
            .is_some()
    );
    Cli::bare()
        .env("FOLO_SERVER", "ftp://wrong.invalid")
        .env_remove("FOLO_TOKEN")
        .one(&format!("bench catalog --server {url}"));
    for (extra, env_val, want_mode) in [("", Some(url), "proxy"), ("", None, "embedded")] {
        let mut c = Cli::bare()
            .env("FOLO_DATA_DIR", s(&b))
            .env("FOLO_GPU_BACKEND", "webgpu")
            .env_remove("FOLO_TOKEN");
        if let Some(v) = env_val {
            c = c.env("FOLO_SERVER", v);
        }
        assert_mcp_mode(&mcp_folo_info(c.cmd(&format!("mcp {extra}"), false), DEFAULT_TIMEOUT), want_mode);
    }
    for (flags, env_val) in [("bench catalog --json", ""), ("mcp --mock", url)] {
        assert_eq!(Cli::bare().env("FOLO_SERVER", env_val).run_raw(flags).0, 2);
    }

    // 3. MCP errors stay off stdout even with `--json` or invalid UTF-8 argv.
    let bare = Cli::bare();
    for (flags, want) in
        [("mcp --json --server ftp://example.com", "--server"), ("--json mcp --extra", "--extra")]
    {
        let (code, stdout, stderr) = bare.run_raw(flags);
        assert!(code == 2 && stdout.is_empty() && stderr.contains(want));
    }
    #[cfg(windows)]
    let flag = <std::ffi::OsString as std::os::windows::ffi::OsStringExt>::from_wide(
        &"--x".encode_utf16().chain([0xD800]).collect::<Vec<_>>(),
    );
    #[cfg(unix)]
    let flag = <std::ffi::OsString as std::os::unix::ffi::OsStringExt>::from_vec(b"--x\xFF".to_vec());
    let out = folo_cmd().arg(flag).args(["mcp", "--json"]).output().unwrap();
    assert!(out.status.code() == Some(2) && out.stdout.is_empty());
    let (code, out, _) = bare.run_raw("--json serve --extra");
    assert_eq!(
        (code, json_lines(&out).pop().unwrap_or_default()["error"]["code"].as_str()),
        (2, Some("usage"))
    );
}
