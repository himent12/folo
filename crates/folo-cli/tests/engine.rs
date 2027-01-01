//! `folo train / val / predict / export` end to end with `--json` on a tiny synthetic dataset,
//! pretrained weights plumbing, quantization, stop/resume, and FOLO v2-Iso parity.

mod common;
#[path = "engine/disk_cache.rs"]
mod disk_cache;
#[path = "engine/infer.rs"]
mod infer;
#[path = "engine/left_out.rs"]
mod left_out;
#[path = "engine/predict_rect.rs"]
mod predict_rect;
#[path = "engine/predict_save.rs"]
mod predict_save;
#[path = "engine/predict_ux.rs"]
mod predict_ux;
#[path = "engine/presets.rs"]
mod presets;
#[path = "engine/resume_folder.rs"]
mod resume_folder;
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
#[path = "engine/start_record.rs"]
mod start_record;
#[path = "engine/step_weights.rs"]
mod step_weights;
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
    Cli, argv, assert_files, assert_match, edit_folo_meta, events_of, folo_cmd, run_cmd_json, s,
    save_tiny_model, varr, vf, vs, vstr, vu, wait_exit_within, write_synth_yolo,
};
use folo_test_support::{ChildGuard, TestDir};
use serde_json::{Value, json};

const UNSTOPPED_EPOCHS: &str = "1000";
const STOP_DEADLINE: Duration = Duration::from_secs(600);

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
fn run_ok(prefix: &[&str], flags: &str) -> Vec<Value> {
    let mut a = argv(prefix, flags);
    a.push("--json");
    let (code, lines, stderr) = folo_with(&a, None);
    assert_eq!(code, 0, "{a:?}: {stderr}");
    lines
}
#[track_caller]
fn run_last(prefix: &[&str], flags: &str) -> Value {
    run_ok(prefix, flags).pop().unwrap()
}
#[track_caller]
fn run_err(prefix: &[&str], flags: &str, exit: i32, want: &str) -> Value {
    let mut a = argv(prefix, flags);
    a.push("--json");
    let (code, lines, stderr) = folo_with(&a, None);
    let e = lines.last().unwrap_or_else(|| panic!("{a:?}: {stderr}"))["error"].clone();
    assert_eq!((code, e["code"].as_str()), (exit, Some(want)), "{a:?}: {e}");
    e
}
#[track_caller]
fn run_err_msg(prefix: &[&str], flags: &str, exit: i32, want: &str, needle: &str) -> Value {
    let e = run_err(prefix, flags, exit, want);
    assert!(vs(&e["message"]).contains(needle), "{prefix:?} {flags}: want `{needle}` in {e}");
    e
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
    fn cli(self: &Arc<Self>, tag: &str) -> Cli {
        Cli::new(tag).cpu().with(&[&self.best, &self.data, &self.images]).keep(Arc::clone(self))
    }
    fn bare(self: &Arc<Self>) -> Cli {
        Cli::bare().cpu().with(&[&self.best, &self.data, &self.images]).keep(Arc::clone(self))
    }
    fn validation_pair(&self) -> (Vec<PathBuf>, folo_data::Image, folo_data::Image) {
        use folo_data::read_image;
        let mut val_files: Vec<_> = std::fs::read_dir(&self.images)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .collect();
        val_files.sort();
        let (img0, img1) = (read_image(&val_files[0]).unwrap(), read_image(&val_files[1]).unwrap());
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
    let fl = "--json --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 1 --set plots=true \
              --set keep_last_epochs=1 --name tiny";
    let train = folo_with(&argv(&["train", "--data", s(&data), "--project", s(&project)], fl), None);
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
    let (data, run) = (&tiny.data, &tiny.run);
    let project = tiny.root.join("runs");
    let nogpu = {
        let (d, p) = (s(data).to_string(), s(&project).to_string());
        let fl = "--json --imgsz 64 --device gpu:7 --name nogpu";
        std::thread::spawn(move || folo_with(&argv(&["train", "--data", &d, "--project", &p], fl), None))
    };

    let (code, lines, stderr) = &tiny.train;
    assert!(*code == 0 && stderr.contains("epoch 1/1"), "{stderr}");
    let events: Vec<&str> = lines.iter().map(|l| vs(&l["event"])).collect();
    assert_eq!((events.first(), &lines[0]["status"]), (Some(&"status"), &json!("running")));
    assert_eq!(events.iter().filter(|e| **e == "epoch").count(), 1);
    assert!(events.contains(&"step") && events.contains(&"log"));
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "status": "completed", "epochs_completed": 1}));
    assert_files(
        run,
        &["config.json", "metrics.jsonl", "weights/last.folo", "weights/best.folo", "samples/epoch_001.json"],
    );
    // From `--set plots=true`.
    let plots = "labels.png train_batch0.jpg results.png PR_curve.png F1_curve.png confusion_matrix.png \
                 confusion_matrix_normalized.png";
    for name in plots.split_whitespace() {
        assert!(folo_data::read_image(&run.join(name)).is_ok(), "{name}");
    }
    assert!(!vs(&done["run_dir"]).contains('\\') && !vs(&done["weights"]["best"]).contains('\\'));
    lines.iter().for_each(assert_no_f32_noise);

    let last = run.join("weights/last.folo");
    let img8 = tiny.images.join("000008.png");
    let t = Cli::new("cli-engine-e2e").cpu().with(&[&tiny.best, data, &tiny.images, &last, &img8, &project]);

    // Resume a finished run: refused with shell-safe quoting (#314).
    let e = t.err(1, "run_not_resumable", "train --resume {3}");
    assert!(vs(&e["hint"]).contains("--model") && vs(&e["hint"]).contains("best.folo"));
    let copy_weights = |folder: &str| {
        let dst = t.join(folder);
        std::fs::create_dir_all(&dst).unwrap();
        for f in ["last.folo", "best.folo"] {
            std::fs::copy(run.join("weights").join(f), dst.join(f)).unwrap();
        }
        dst
    };
    use folo_api::json::path as jp;
    let spaced = copy_weights("run with space/weights");
    let (code, lines, stderr) =
        folo_with(&["train", "--json", "--resume", s(&spaced.join("last.folo"))], None);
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
    let vlines = t.lines("val --model {0} --data {1} --workers 1");
    assert_eq!(vlines.len(), 1);
    let w = json!({"imgsz": 64, "images": 4, "split": "val", "device": "cpu", "score": "none"});
    assert_match(&vlines[0], w);
    assert!(vf(&vlines[0]["map50"]) >= 0.0 && vlines[0]["per_class"].is_array());

    // predict + `--save`
    let plines = t.lines("predict --model {0} {2} --save @pred --conf 0.01");
    let preds = events_of(&plines, "prediction");
    assert_eq!(preds.len(), 4);
    for p in &preds {
        assert_match(p, json!({"image": {"width": 64, "height": 64}}));
        assert!(vf(&p["timing"]["total_ms"]) > 0.0 && PathBuf::from(vs(&p["saved"])).is_file());
        for b in varr(&p["boxes"]) {
            assert!(["circle", "square"].contains(&vs(&b["name"])) && vf(&b["score"]) >= 0.01);
        }
    }
    let done = plines.last().unwrap();
    assert_match(done, json!({"event": "done", "first_timing": preds[0]["timing"]}));
    assert!(!vs(&done["saved_to"]).contains('\\'));
    let rest: f64 = preds[1..].iter().map(|p| vf(&p["timing"]["total_ms"])).sum();
    assert!((vf(&done["mean_timing"]["total_ms"]) - rest / 3.0).abs() < 1e-3);
    let timings = preds.iter().map(|p| &p["timing"]).chain([&done["mean_timing"], &done["first_timing"]]);
    for (k, v) in timings.flat_map(|tm| tm.as_object().unwrap()) {
        let decs = v.to_string().split_once('.').map_or(0, |(_, d)| d.len());
        assert!(vf(v) >= 0.0 && decs <= 4, "{k}: {v}");
    }

    t.usage("predict --model {0} {2} --save {2}");
    std::fs::create_dir_all(t.join("other")).unwrap();
    std::fs::copy(&img8, t.join("other/000008.png")).unwrap();
    t.ok("predict --model {0} {4} @other --save @pred2");
    assert_files(&t.join("pred2"), &["000008.png", "000008_2.png"]);
    t.bad("val --model {0} --data {1} --conf 2");

    // export: fused f16, auto-numbered defaults, concurrent exports, invalid weights, ONNX.
    let r = t.ok("export --model {0} --output @tiny-f16.folo");
    assert_match(&r, json!({"dtype": "f16", "source": "ema"}));
    assert!(vu(&r["bytes"]) < std::fs::metadata(&tiny.best).unwrap().len() / 4);
    t.ok("predict --model @tiny-f16.folo {4}");
    let exp_copy = t.join("weights/best.folo");
    std::fs::create_dir_all(exp_copy.parent().unwrap()).unwrap();
    std::fs::copy(&tiny.best, &exp_copy).unwrap();
    assert!(vs(&t.ok("export --model @weights/best.folo")["path"]).ends_with("weights/best-f16.folo"));
    assert!(vs(&t.ok("export --model @weights/best.folo")["path"]).ends_with("weights/best-f16-2.folo"));
    t.exists("export --model {0} --output @tiny-f16.folo");

    let mut paths: Vec<String> = (0..4)
        .map(|_| {
            let b = exp_copy.clone();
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

    let r = t.ok("export --model @weights/best.folo --format onnx");
    assert!(vs(&r["path"]).ends_with("best.onnx"));
    assert_match(&r, json!({"format": "onnx", "opset": 17, "imgsz": 64}));
    assert_eq!(r["inputs"][0], json!({"name": "images", "dtype": "float", "shape": [1, 3, 64, 64]}));
    assert!(r["outputs"][0]["shape"] == json!([1, 64, 84]) && r["outputs"][1]["name"] == "cls_raw");
    assert_eq!(std::fs::metadata(vs(&r["path"])).unwrap().len(), vu(&r["bytes"]));

    let r = t.ok("export --model @weights/best.folo --format onnx --half --decode --dynamic");
    assert!(vs(&r["path"]).ends_with("best-decoded-f16.onnx"));
    let dets = json!({"name": "detections", "dtype": "float16", "shape": ["batch", "anchors", 6]});
    assert_eq!(r["outputs"][0], dets);
    t.usages(&[
        "export --model {0} --half",
        "export --model {0} --format onnx --dynamic --batch 2",
        "export --model {0} --format onnx --imgsz 100",
    ]);

    // Export never touches input (`.tmp` or `..`); predict never writes through hardlinks or collides on case.
    std::fs::copy(&tiny.best, t.join("decoy.folo.tmp")).unwrap();
    let before = std::fs::read(t.join("decoy.folo.tmp")).unwrap();
    t.ok("export --model @decoy.folo.tmp --output @decoy.folo");
    assert_eq!(std::fs::read(t.join("decoy.folo.tmp")).unwrap(), before);
    t.usage("export --model @weights/best.folo --output @weights/../weights/best.folo");

    for d in ["linked", "src", "upper", "lower"] {
        std::fs::create_dir_all(t.join(d)).unwrap();
    }
    let img9 = tiny.images.join("000009.png");
    std::fs::copy(&img9, t.join("src/h.png")).unwrap();
    std::fs::hard_link(t.join("src/h.png"), t.join("linked/h.png")).unwrap();
    let before = std::fs::read(t.join("src/h.png")).unwrap();
    t.ok("predict --model {0} @src --save @linked");
    assert_eq!(std::fs::read(t.join("src/h.png")).unwrap(), before);

    std::fs::copy(&img9, t.join("upper/A.png")).unwrap();
    std::fs::copy(&img9, t.join("lower/a.png")).unwrap();
    let clines = t.lines("predict --model {0} @upper @lower --save @pred3");
    let saved: Vec<String> =
        clines.iter().filter_map(|l| l["saved"].as_str().map(str::to_lowercase)).collect();
    assert!(saved.len() == 2 && saved[0] != saved[1]);

    t.bads(&[
        "train --data {1} --project {5} --lr0 -1",
        "train --data {1} --project {5} --imgsz 100 --name bad",
    ]);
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
    let image = first_file(&tiny.images);
    let t = Cli::new("cli-quantize-int8").cpu().with(&[&tiny.best, &tiny.data, &image]);

    std::fs::copy(&tiny.best, t.join("calibrated.folo")).unwrap();
    common::insert_meta_keys(
        &t.join("calibrated.folo"),
        &[("folo.rank_table", "{}"), ("folo.edge_table", "{}")],
    );
    let r = t.ok("quantize --model @calibrated.folo --data {1} --output @tiny-int8.folo --images 6");
    assert_match(&t.ok("describe @tiny-int8.folo"), json!({"rank_table":false, "edge_table":false}));
    assert_match(&r, json!({"images": 6, "method": "percentile", "tail": 1e-4}));
    assert!(vu(&r["boundaries"]) > 50, "{r}");

    t.exists("quantize --model {0} --data {1} --output @tiny-int8.folo");
    t.usage("quantize --model {0} --data {1} --imgsz 100");

    let r = t.ok("quantize --model {0} --data {1} --output @mse-int8.folo --images 2 --method mse");
    assert_eq!((r["method"].as_str(), r["tail"].as_f64()), (Some("mse"), None));

    let v = t.ok("val --model @tiny-int8.folo --data {1} --precision int8");
    assert_match(&v, json!({"dtype": "int8", "device": "cpu"}));
    assert_eq!(t.lines("predict --model @tiny-int8.folo {2} --precision int8")[0]["dtype"], "int8");
    assert_eq!(t.lines("predict --model @tiny-int8.folo {2} --device cpu")[0]["dtype"], "f32");

    let e = t.err(1, "invalid_weights", "predict --model {0} {2} --precision int8");
    assert!(vs(&e["hint"]).contains("folo quantize"));
    t.usage("predict --model @tiny-int8.folo {2} --precision int8 --device gpu:0");
    assert_eq!(t.run("predict --model @tiny-int8.folo --precision f16 --half {2}").0, 2);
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
    let t = Cli::new("cli-stop").cpu();
    let (data, project) = (t.join("shapes"), t.join("runs"));
    write_synth_yolo(&data, 16, 64, &["circle", "square"], 42, 0.25);
    let run = project.join("long");
    let fl = format!("--device cpu --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --workers 1 --name long");
    let records = train_until_stopped(&argv(&["--data", s(&data), "--project", s(&project)], &fl), &run);
    let done = records.last().unwrap();
    let finished = vu(&done["epochs_completed"]);
    assert_match(done, json!({"event": "done", "status": "stopped"}));
    assert!(finished >= 1 && !run.join("stop").exists());
    t.err(1, "run_not_active", "stop @runs/long");
    assert!(!run.join("stop").exists());
    t.err(3, "run_not_found", "stop @shapes");

    let e = t.bad("train --resume @runs/long/weights/last.folo --epochs 9");
    assert!(vs(&e["message"]).contains(&format!("--epochs 9 differs from the run's {UNSTOPPED_EPOCHS}")));
    let fl = format!("--epochs {UNSTOPPED_EPOCHS} --batch 4 --json-events epoch");
    let lines = train_until_stopped(&argv(&["--resume", s(&run.join("weights/last.folo"))], &fl), &run);
    let done = lines.last().unwrap();
    assert!(lines.iter().all(|l| l["event"] != "step") && done["status"] == "stopped");
    assert!(vu(&done["epochs_completed"]) > finished);
}

#[test]
fn format_picks_the_labels_and_resume_keeps_it() {
    let t = Cli::new("cli-format").cpu();
    let (data, project) = (t.join("both"), t.join("runs"));
    write_synth_yolo(&data, 16, 64, &["circle", "square"], 42, 0.25);
    t.ok("dataset convert @both @conv --to coco");
    std::fs::create_dir_all(data.join("annotations")).unwrap();
    for e in std::fs::read_dir(t.join("conv/annotations")).unwrap().flatten() {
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
    let cfg: Value = common::read_json(&run.join("config.json"));
    assert_eq!(cfg["classes"], json!(["ring", "square"]));

    let ckpt = run.join("weights/last.folo");
    set_train_key(&ckpt, "data_format", json!("auto"));
    assert_eq!(train_one(&["--resume", s(&ckpt)], "--format coco")["status"], "stopped");
    assert_eq!(train_one(&["--resume", s(&ckpt)], "")["status"], "stopped");
}

#[test]
fn resume_keeps_the_runs_device() {
    let t = Cli::new("cli-resume-device");
    let (data, project) = (t.join("shapes"), t.join("runs"));
    write_synth_yolo(&data, 8, 64, &["circle", "square", "triangle"], 42, 0.25);
    let run = project.join("dev");
    let fl = format!("--device cpu --workers 1 --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --name dev");
    let r = train_until_stopped(&argv(&["--data", s(&data), "--project", s(&project)], &fl), &run);
    assert_eq!(r.last().unwrap()["status"], "stopped");
    let ckpt = run.join("weights/last.folo");
    set_train_key(&ckpt, "device", json!("gpu:7"));

    for from in ["@runs/dev/weights/last.folo", "@runs/dev"] {
        t.err(3, "device_not_found", &format!("train --resume {from} --json-events epoch"));
    }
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
    let t = Cli::new("cli-config-hints").cpu();
    write_synth_yolo(&t.join("shapes"), 4, 32, &["circle", "square", "triangle"], 2, 0.5);
    save_tiny_model(&t.join("m.folo"), &["circle", "square", "triangle"], None, 1);
    let image = first_file(&t.join("shapes/images/train"));
    let t = t.with(&[&image]);
    for (cmd, spec) in [
        ("predict", "predict --model @m.folo {0} --conf 2"),
        ("val", "val --model @m.folo --data @shapes --imgsz 100"),
        ("train", "train --data @shapes --project @runs --imgsz 100"),
    ] {
        let e = t.bad(spec);
        assert!(
            e["hint"].as_str().unwrap_or_default().contains(&format!("folo describe {cmd} --json")),
            "{e}"
        );
    }
}

#[test]
fn a_model_file_with_an_unknown_setting_is_not_called_a_wrong_file() {
    let t = Cli::new("cli-unknown-setting").cpu();
    let model = t.join("m.folo");
    save_tiny_model(&model, &["a"], None, 1);
    edit_folo_meta(&model, |meta| {
        let mut config: Value = serde_json::from_str(vs(&meta["folo.config"])).unwrap();
        config["from_the_future"] = json!(true);
        meta.insert("folo.config".into(), Value::String(config.to_string()));
        meta.insert("folo.version".into(), json!("999.0.0"));
    });
    let e = run_err(&["export", "--model", s(&model)], "", 1, "invalid_weights");
    let message = vs(&e["message"]);
    assert!(message.contains("m.folo: ") && message.contains("unknown setting `from_the_future`"), "{e}");
    assert!(message.ends_with("update to 999.0.0 or newer") && e["hint"].is_null(), "{e}");
}
