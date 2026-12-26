//! `folo train / val / predict / export` end to end with `--json` on a tiny synthetic dataset,
//! pretrained weights plumbing, quantization, stop/resume, and FOLO v2-Iso parity.

mod common;
#[path = "engine/infer.rs"]
mod infer;
#[path = "engine/presets.rs"]
mod presets;
#[path = "engine/s12_features.rs"]
mod s12_features;
#[path = "engine/s13_features.rs"]
mod s13_features;
#[path = "engine/s14_folo2.rs"]
mod s14_folo2;
#[path = "engine/s15_thresholds.rs"]
mod s15_thresholds;
#[path = "engine/score.rs"]
mod score;
#[path = "engine/stream.rs"]
mod stream;
#[path = "engine/video.rs"]
mod video;
#[path = "engine/weights.rs"]
mod weights;

use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use common::{
    argv, assert_match, edit_folo_meta, folo_cmd, run_cmd_json, s, save_tiny_model, varr, vs, vstr,
    wait_exit_within, write_synth_yolo,
};
use folo_test_support::{ChildGuard, TestDir};
use serde_json::{Value, json};

const UNSTOPPED_EPOCHS: &str = "1000";
const STOP_DEADLINE: Duration = Duration::from_secs(600);

fn folo(args: &[&str]) -> (i32, Vec<Value>, String) {
    folo_with(args, None)
}

fn folo_with(args: &[&str], cache: Option<&Path>) -> (i32, Vec<Value>, String) {
    let mut cmd = folo_cmd();
    cmd.args(args);
    if let Some(cache) = cache {
        cmd.env("FOLO_WEIGHTS_DIR", cache);
    }
    if matches!(args.first(), Some(&"train" | &"val" | &"predict" | &"profile"))
        && !args.contains(&"--device")
    {
        cmd.args(["--device", "cpu"]);
    }
    run_cmd_json(&mut cmd)
}

#[track_caller]
fn run_ok_in(prefix: &[&str], flags: &str, cache: Option<&Path>) -> Vec<Value> {
    let mut a = argv(prefix, flags);
    a.push("--json");
    let (code, lines, stderr) = folo_with(&a, cache);
    assert_eq!(code, 0, "{a:?}: {stderr}");
    lines
}
#[track_caller]
fn run_ok(prefix: &[&str], flags: &str) -> Vec<Value> {
    run_ok_in(prefix, flags, None)
}
#[track_caller]
fn run_last(prefix: &[&str], flags: &str) -> Value {
    run_ok(prefix, flags).pop().unwrap()
}
#[track_caller]
fn run_err_in(prefix: &[&str], flags: &str, exit: i32, want: &str, cache: Option<&Path>) -> Value {
    let mut a = argv(prefix, flags);
    a.push("--json");
    let (code, lines, stderr) = folo_with(&a, cache);
    let e = lines.last().unwrap_or_else(|| panic!("{a:?}: {stderr}"))["error"].clone();
    assert_eq!((code, e["code"].as_str()), (exit, Some(want)), "{a:?}: {e}");
    e
}
#[track_caller]
fn run_err(prefix: &[&str], flags: &str, exit: i32, want: &str) -> Value {
    run_err_in(prefix, flags, exit, want, None)
}

const TRACK_FLAGS: [&str; 9] = [
    "--track",
    "--track-high-thresh",
    "0.001",
    "--track-low-thresh",
    "0.0005",
    "--track-new-thresh",
    "0.001",
    "--track-min-hits",
    "1",
];

fn predict_cmd(model: &Path) -> std::process::Command {
    let mut cmd = folo_cmd();
    cmd.args(["predict", "--json", "--model", s(model), "--device", "cpu"]);
    cmd
}

fn first_file(dir: &Path) -> PathBuf {
    std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).find(|p| p.is_file()).unwrap()
}

struct TinyRun {
    root: TestDir,
    data: PathBuf,
    run: PathBuf,
    train: (i32, Vec<Value>, String),
    best: PathBuf,
    images: PathBuf,
}

impl TinyRun {
    fn inference_args(&self) -> ([&str; 5], [&str; 4]) {
        let best = s(&self.best);
        let val = ["val", "--model", best, "--data", s(&self.data)];
        let pred = ["predict", "--model", best, s(&self.images)];
        (val, pred)
    }

    fn validation_pair(&self) -> (Vec<PathBuf>, folo_data::Image, folo_data::Image) {
        use folo_data::read_image;
        let mut val_files: Vec<_> = std::fs::read_dir(&self.images)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .collect();
        val_files.sort();
        let img0 = read_image(&val_files[0]).unwrap();
        let img1 = read_image(&val_files[1]).unwrap();
        assert_eq!((img0.width, img0.height), (64, 64));
        (val_files, img0, img1)
    }
}

fn tiny_run() -> Arc<TinyRun> {
    static RUN: Mutex<Weak<TinyRun>> = Mutex::new(Weak::new());
    let mut shared = RUN.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(run) = shared.upgrade() {
        return run;
    }
    let root = TestDir::new("cli-engine");
    // Space in folder name: hints that print it must quote it (#314).
    let (data, project) = (root.join("shapes set"), root.join("runs"));
    write_synth_yolo(&data, 12, 64, &["circle", "square"], 5, 4.0 / 12.0);
    let fl = "--json --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 1 --name tiny";
    let train = folo(&argv(&["train", "--data", s(&data), "--project", s(&project)], fl));
    let run = project.join("tiny");
    let best = run.join("weights/best.folo");
    let images = data.join("images/val");
    let run = Arc::new(TinyRun { run, data, root, train, best, images });
    *shared = Arc::downgrade(&run);
    run
}

#[test]
fn train_val_predict_export_with_json() {
    let tiny = tiny_run();
    let (root, data, run) = (&tiny.root, &tiny.data, &tiny.run);
    let project = root.join("runs");
    let nogpu = {
        let (d, p) = (s(data).to_string(), s(&project).to_string());
        let fl = "--json --imgsz 64 --device gpu:7 --name nogpu";
        std::thread::spawn(move || folo(&argv(&["train", "--data", &d, "--project", &p], fl)))
    };

    let (code, lines, stderr) = &tiny.train;
    assert!(*code == 0 && stderr.contains("epoch 1/1"), "{stderr}");
    let events: Vec<&str> = lines.iter().map(|l| vs(&l["event"])).collect();
    assert_eq!((events.first(), &lines[0]["status"]), (Some(&"status"), &json!("running")));
    assert_eq!(events.iter().filter(|e| **e == "epoch").count(), 1);
    assert!(events.contains(&"step") && events.contains(&"log"));
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "status": "completed", "epochs_completed": 1}));
    for f in
        ["config.json", "metrics.jsonl", "weights/last.folo", "weights/best.folo", "samples/epoch_001.json"]
    {
        assert!(run.join(f).is_file(), "{f} missing");
    }
    let best = run.join("weights/best.folo");
    let (bs, ds) = (s(&best), s(data));
    assert!(!vs(&done["run_dir"]).contains('\\') && !vs(&done["weights"]["best"]).contains('\\'));
    lines.iter().for_each(assert_no_f32_noise);

    // Resume a finished run: refused with shell-safe quoting (#314).
    let e = run_err(&["train", "--resume", s(&run.join("weights/last.folo"))], "", 1, "run_not_resumable");
    assert!(vs(&e["hint"]).contains("--model") && vs(&e["hint"]).contains("best.folo"));
    let copy_weights = |folder: &str| {
        let dst = root.join(folder);
        std::fs::create_dir_all(&dst).unwrap();
        for f in ["last.folo", "best.folo"] {
            std::fs::copy(run.join("weights").join(f), dst.join(f)).unwrap();
        }
        dst
    };
    use folo_api::json::path as jp;
    let spaced = copy_weights("run with space/weights");
    let (code, lines, stderr) = folo(&["train", "--json", "--resume", s(&spaced.join("last.folo"))]);
    let cmd = format!(
        "folo train --model \"{}\" --data \"{}\" --epochs <n>",
        jp(spaced.join("best.folo")),
        jp(data)
    );
    assert!(
        code == 1 && vs(&lines.last().unwrap()["error"]["hint"]).ends_with(&cmd) && stderr.contains(&cmd)
    );
    let dollar = copy_weights("run$HOME/weights");
    let hint = format!(
        "folo train --model <model> --data \"{}\" --epochs <n>. In place of <model>, paste this path quoted for your shell: {}",
        jp(data),
        jp(dollar.join("best.folo"))
    );
    let e = run_err(&["train", "--resume", s(&dollar.join("last.folo"))], "", 1, "run_not_resumable");
    assert!(vs(&e["hint"]).ends_with(&hint), "{e}");

    // val
    let lines = run_ok(&["val", "--model", bs, "--data", ds], "--workers 1");
    assert_eq!(lines.len(), 1);
    assert_match(
        &lines[0],
        json!({"imgsz": 64, "images": 4, "split": "val", "device": "cpu", "score": "none"}),
    );
    assert!(lines[0]["map50"].as_f64().unwrap() >= 0.0 && lines[0]["per_class"].is_array());

    // predict + `--save`
    let (saved, images) = (root.join("pred"), data.join("images/val"));
    let lines = run_ok(&["predict", "--model", bs, s(&images), "--save", s(&saved)], "--conf 0.01");
    let preds: Vec<&Value> = lines.iter().filter(|l| l["event"] == "prediction").collect();
    assert_eq!(preds.len(), 4);
    for p in &preds {
        assert_match(p, json!({"image": {"width": 64, "height": 64}}));
        assert!(p["timing"]["total_ms"].as_f64().unwrap() > 0.0 && PathBuf::from(vs(&p["saved"])).is_file());
        for b in varr(&p["boxes"]) {
            assert!(["circle", "square"].contains(&vs(&b["name"])) && b["score"].as_f64().unwrap() >= 0.01);
        }
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "first_timing": preds[0]["timing"]}));
    assert!(!vs(&done["saved_to"]).contains('\\'));
    let rest: f64 = preds[1..].iter().map(|p| p["timing"]["total_ms"].as_f64().unwrap()).sum();
    assert!((done["mean_timing"]["total_ms"].as_f64().unwrap() - rest / 3.0).abs() < 1e-3);
    let timings = preds.iter().map(|p| &p["timing"]).chain([&done["mean_timing"], &done["first_timing"]]);
    for (k, v) in timings.flat_map(|t| t.as_object().unwrap()) {
        let decs = v.to_string().split_once('.').map_or(0, |(_, d)| d.len());
        assert!(v.as_f64().unwrap() >= 0.0 && decs <= 4, "{k}: {v}");
    }

    run_err(&["predict", "--model", bs, s(&images), "--save", s(&images)], "", 2, "usage");
    let (other, both) = (root.join("other"), root.join("pred2"));
    std::fs::create_dir_all(&other).unwrap();
    std::fs::copy(images.join("000008.png"), other.join("000008.png")).unwrap();
    let img8 = images.join("000008.png");
    run_ok(&["predict", "--model", bs, s(&img8), s(&other), "--save", s(&both)], "");
    assert!(both.join("000008.png").is_file() && both.join("000008_2.png").is_file());
    run_err(&["val", "--model", bs, "--data", ds], "--conf 2", 2, "invalid_config");

    // export: fused f16, auto-numbered defaults, concurrent exports, invalid weights, ONNX.
    let out = root.join("tiny-f16.folo");
    let r = run_last(&["export", "--model", bs, "--output", s(&out)], "");
    assert_match(&r, json!({"dtype": "f16", "source": "ema"}));
    assert!(r["bytes"].as_u64().unwrap() < std::fs::metadata(&best).unwrap().len() / 4);
    run_ok(&["predict", "--model", s(&out), s(&img8)], "");
    assert!(vs(&run_last(&["export", "--model", bs], "")["path"]).ends_with("weights/best-f16.folo"));
    assert!(vs(&run_last(&["export", "--model", bs], "")["path"]).ends_with("weights/best-f16-2.folo"));
    run_err(&["export", "--model", bs, "--output", s(&out)], "", 1, "output_exists");

    let mut paths: Vec<String> = (0..4)
        .map(|_| {
            let b = best.clone();
            std::thread::spawn(move || vstr(&run_last(&["export", "--model", s(&b)], "")["path"]))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect();
    paths.sort();
    paths.dedup();
    assert_eq!(paths.len(), 4, "{paths:?}");

    let e = run_err(&["export", "--model", s(&data.join("data.yaml"))], "", 1, "invalid_weights");
    assert!(vs(&e["message"]).contains("is not a .folo weights file"));

    let r = run_last(&["export", "--model", bs], "--format onnx");
    assert!(vs(&r["path"]).ends_with("best.onnx"));
    assert_match(&r, json!({"format": "onnx", "opset": 17, "imgsz": 64}));
    assert_eq!(r["inputs"][0], json!({"name": "images", "dtype": "float", "shape": [1, 3, 64, 64]}));
    assert_eq!(
        (&r["outputs"][0]["shape"], &r["outputs"][1]["name"]),
        (&json!([1, 64, 84]), &json!("cls_raw"))
    );
    assert_eq!(std::fs::metadata(vs(&r["path"])).unwrap().len(), r["bytes"].as_u64().unwrap());

    let r = run_last(&["export", "--model", bs], "--format onnx --half --decode --dynamic");
    assert!(vs(&r["path"]).ends_with("best-decoded-f16.onnx"));
    let det = json!({"name": "detections", "dtype": "float16", "shape": ["batch", "anchors", 6]});
    assert_eq!(r["outputs"][0], det);
    for bad in ["--half", "--format onnx --dynamic --batch 2", "--format onnx --imgsz 100"] {
        run_err(&["export", "--model", bs], bad, 2, "usage");
    }

    // Export never touches input (`.tmp` or `..`); predict never writes through hardlinks or collides on case.
    let decoy = root.join("decoy.folo.tmp");
    std::fs::copy(&best, &decoy).unwrap();
    let before = std::fs::read(&decoy).unwrap();
    run_ok(&["export", "--model", s(&decoy), "--output", s(&root.join("decoy.folo"))], "");
    assert_eq!(std::fs::read(&decoy).unwrap(), before);
    run_err(
        &["export", "--model", bs, "--output", s(&run.join("weights/../weights/best.folo"))],
        "",
        2,
        "usage",
    );

    let (linked, src, upper, lower, cased) =
        (root.join("linked"), root.join("src"), root.join("upper"), root.join("lower"), root.join("pred3"));
    for d in [&linked, &src, &upper, &lower] {
        std::fs::create_dir_all(d).unwrap();
    }
    let img9 = images.join("000009.png");
    std::fs::copy(&img9, src.join("h.png")).unwrap();
    std::fs::hard_link(src.join("h.png"), linked.join("h.png")).unwrap();
    let before = std::fs::read(src.join("h.png")).unwrap();
    run_ok(&["predict", "--model", bs, s(&src), "--save", s(&linked)], "");
    assert_eq!(std::fs::read(src.join("h.png")).unwrap(), before);

    std::fs::copy(&img9, upper.join("A.png")).unwrap();
    std::fs::copy(&img9, lower.join("a.png")).unwrap();
    let lines = run_ok(&["predict", "--model", bs, s(&upper), s(&lower), "--save", s(&cased)], "");
    let saved: Vec<String> =
        lines.iter().filter_map(|l| l["saved"].as_str().map(str::to_lowercase)).collect();
    assert!(saved.len() == 2 && saved[0] != saved[1]);

    run_err(&["train", "--data", ds, "--project", s(&project)], "--lr0 -1", 2, "invalid_config");
    run_err(
        &["train", "--data", ds, "--project", s(&project)],
        "--imgsz 100 --name bad",
        2,
        "invalid_config",
    );
    assert!(!project.join("bad").exists());

    let (code, lines, _) = nogpu.join().unwrap();
    let e = &lines.last().unwrap()["error"];
    assert!(code == 3 && e["code"] == "device_not_found" && vs(&e["hint"]).contains("cpu"));
    assert!(!project.join("nogpu").exists());
}

#[test]
fn quantize_then_int8_val_and_predict() {
    let tiny = tiny_run();
    assert_eq!(tiny.train.0, 0, "{}", tiny.train.2);
    let (data, best, out) =
        (&tiny.data, tiny.run.join("weights/best.folo"), tiny.root.join("tiny-int8.folo"));
    let (bs, ds, os) = (s(&best), s(data), s(&out));
    let r = run_last(&["quantize", "--model", bs, "--data", ds, "--output", os], "--images 6");
    assert_match(&r, json!({"images": 6, "method": "percentile", "tail": 1e-4}));
    assert!(r["boundaries"].as_u64().unwrap() > 50, "{r}");

    run_err(&["quantize", "--model", bs, "--data", ds, "--output", os], "", 1, "output_exists");
    run_err(&["quantize", "--model", bs, "--data", ds], "--imgsz 100", 2, "usage");

    let mse = out.with_file_name("mse-int8.folo");
    let r =
        run_last(&["quantize", "--model", bs, "--data", ds, "--output", s(&mse)], "--images 2 --method mse");
    assert_eq!((r["method"].as_str(), r["tail"].as_f64()), (Some("mse"), None));

    let v = run_last(&["val", "--model", os, "--data", ds], "--precision int8");
    assert_match(&v, json!({"dtype": "int8", "device": "cpu"}));
    let image = first_file(&data.join("images/val"));
    let is = s(&image);
    assert_eq!(run_ok(&["predict", "--model", os, is], "--precision int8")[0]["dtype"], "int8");
    assert_eq!(run_ok(&["predict", "--model", os, is], "--device cpu")[0]["dtype"], "f32");

    let e = run_err(&["predict", "--model", bs, is], "--precision int8", 1, "invalid_weights");
    assert!(vs(&e["hint"]).contains("folo quantize"));
    run_err(&["predict", "--model", os, is], "--precision int8 --device gpu:0", 2, "usage");
    assert_eq!(folo(&["predict", "--model", os, "--precision", "f16", "--half", is]).0, 2);
}

fn assert_no_f32_noise(v: &Value) {
    match v {
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap();
            if (x as f32) as f64 == x {
                assert_eq!(x.to_string(), (x as f32).to_string(), "f32 noise in {v}");
            }
        }
        Value::Array(a) => a.iter().for_each(assert_no_f32_noise),
        Value::Object(o) => o.values().for_each(assert_no_f32_noise),
        _ => {}
    }
}

fn train_until_stopped(args: &[&str], run: &Path) -> Vec<Value> {
    let deadline = Instant::now() + STOP_DEADLINE;
    let mut c = folo_cmd();
    c.args(["train", "--json"])
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let mut child: ChildGuard = c.spawn().unwrap().into();
    let (tx, rx) = std::sync::mpsc::channel();
    let stdout = child.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines().map_while(std::io::Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let (mut records, mut asked) = (Vec::new(), false);
    while let Ok(line) = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(l) => Ok(l),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(()),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("train {args:?} timed out (stop={asked})"),
    } {
        let v: Value = serde_json::from_str(&line).unwrap();
        if v["event"] == "epoch" && !asked {
            assert_eq!(run_last(&["stop", s(run)], "")["event"], "stop_requested");
            asked = true;
        }
        records.push(v);
    }
    let st = wait_exit_within(&mut child, deadline.saturating_duration_since(Instant::now()));
    assert!(st.expect("did not exit").success());
    records
}

#[test]
fn stop_resume_and_epoch_only_records() {
    let root = TestDir::new("cli-stop");
    let (data, project) = (root.join("shapes"), root.join("runs"));
    write_synth_yolo(&data, 16, 64, &["circle", "square"], 42, 0.25);
    let run = project.join("long");
    let fl = format!("--device cpu --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --workers 1 --name long");
    let records = train_until_stopped(&argv(&["--data", s(&data), "--project", s(&project)], &fl), &run);
    let done = records.last().unwrap();
    let finished = done["epochs_completed"].as_u64().unwrap();
    assert_match(done, json!({"event": "done", "status": "stopped"}));
    assert!(finished >= 1 && !run.join("stop").exists());
    run_err(&["stop", s(&run)], "", 1, "run_not_active");
    assert!(!run.join("stop").exists());
    run_err(&["stop", s(&data)], "", 3, "run_not_found");

    let last = run.join("weights/last.folo");
    let e = run_err(&["train", "--resume", s(&last)], "--epochs 9", 2, "invalid_config");
    assert!(vs(&e["message"]).contains(&format!("--epochs 9 differs from the run's {UNSTOPPED_EPOCHS}")));
    let fl = format!("--epochs {UNSTOPPED_EPOCHS} --batch 4 --json-events epoch");
    let lines = train_until_stopped(&argv(&["--resume", s(&last)], &fl), &run);
    let done = lines.last().unwrap();
    assert!(lines.iter().all(|l| l["event"] != "step") && done["status"] == "stopped");
    assert!(done["epochs_completed"].as_u64().unwrap() > finished);
}

#[test]
fn format_picks_the_labels_and_resume_keeps_it() {
    let root = TestDir::new("cli-format");
    let (data, conv, project) = (root.join("both"), root.join("conv"), root.join("runs"));
    write_synth_yolo(&data, 16, 64, &["circle", "square"], 42, 0.25);
    run_ok(&["dataset", "convert", s(&data), s(&conv)], "--to coco");
    std::fs::create_dir_all(data.join("annotations")).unwrap();
    for e in std::fs::read_dir(conv.join("annotations")).unwrap().flatten() {
        let txt = std::fs::read_to_string(e.path()).unwrap().replace("\"circle\"", "\"ring\"");
        std::fs::write(data.join("annotations").join(e.file_name()), txt).unwrap();
    }
    let run = project.join("coco");
    let train_one = |prefix: &[&str], flags: &str| {
        let a = argv(&[&["--device", "cpu", "--workers", "1"][..], prefix].concat(), flags);
        train_until_stopped(&a, &run).pop().unwrap()
    };
    let fl = format!("--format coco --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --name coco");
    assert_eq!(train_one(&["--data", s(&data), "--project", s(&project)], &fl)["status"], "stopped");
    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(run.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["classes"], json!(["ring", "square"]));

    let ckpt = run.join("weights/last.folo");
    set_train_key(&ckpt, "data_format", json!("auto"));
    assert_eq!(train_one(&["--resume", s(&ckpt)], "--format coco")["status"], "stopped");
    assert_eq!(train_one(&["--resume", s(&ckpt)], "")["status"], "stopped");
}

#[test]
fn resume_keeps_the_runs_device() {
    let root = TestDir::new("cli-resume-device");
    let (data, project) = (root.join("shapes"), root.join("runs"));
    write_synth_yolo(&data, 8, 64, &["circle", "square", "triangle"], 42, 0.25);
    let run = project.join("dev");
    let fl = format!("--device cpu --workers 1 --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --name dev");
    let r = train_until_stopped(&argv(&["--data", s(&data), "--project", s(&project)], &fl), &run);
    assert_eq!(r.last().unwrap()["status"], "stopped");
    let ckpt = run.join("weights/last.folo");
    set_train_key(&ckpt, "device", json!("gpu:7"));

    let mut c = folo_cmd();
    c.args(["train", "--json", "--resume", s(&ckpt), "--json-events", "epoch"]);
    let (code, lines, _) = run_cmd_json(&mut c);
    assert_eq!((code, lines.last().unwrap()["error"]["code"].as_str()), (3, Some("device_not_found")));

    let lines = train_until_stopped(&argv(&["--resume", s(&ckpt)], "--device cpu --json-events epoch"), &run);
    assert!(lines.last().unwrap()["status"] == "stopped" && lines.iter().any(|l| l["event"] == "epoch"));
}

fn set_train_key(path: &Path, key: &str, value: Value) {
    edit_folo_meta(path, |meta| {
        let mut train: Value = serde_json::from_str(vs(&meta["folo.train"])).unwrap();
        train[key] = value;
        meta.insert("folo.train".into(), Value::String(train.to_string()));
    });
}

#[test]
fn invalid_config_hints_name_the_command() {
    let root = TestDir::new("cli-config-hints");
    let (data, model, runs) = (root.join("shapes"), root.join("m.folo"), root.join("runs"));
    write_synth_yolo(&data, 4, 32, &["circle", "square", "triangle"], 2, 0.5);
    save_tiny_model(&model, &["circle", "square", "triangle"], None, 1);
    let image = first_file(&data.join("images/train"));
    for (cmd, prefix, flags) in [
        ("predict", vec!["predict", "--model", s(&model), s(&image)], "--conf 2"),
        ("val", vec!["val", "--model", s(&model), "--data", s(&data)], "--imgsz 100"),
        ("train", vec!["train", "--data", s(&data), "--project", s(&runs)], "--imgsz 100"),
    ] {
        let e = run_err(&prefix, flags, 2, "invalid_config");
        assert!(
            e["hint"].as_str().unwrap_or_default().contains(&format!("folo describe {cmd} --json")),
            "{e}"
        );
    }
}
