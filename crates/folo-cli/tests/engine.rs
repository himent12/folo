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

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use common::{
    Cli, JsonPipe, assert_files, assert_match, edit_folo_meta, events_of, folo_cmd, s, save_tiny_model, varr,
    vf, vs, vu, write_synth_yolo,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const UNSTOPPED_EPOCHS: &str = "1000";
const STOP_DEADLINE: Duration = Duration::from_secs(600);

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
    let (data, project) = (root.join("shapes set"), root.join("runs"));
    write_synth_yolo(&data, 12, 64, &["circle", "square"], 5, 4.0 / 12.0);
    let train = Cli::bare().cpu().with(&[&data, &project]).run(
        "train --data {0} --project {1} --imgsz 64 --batch 4 --epochs 1 --workers 2 \
         --close-mosaic 1 --set plots=true --set keep_last_epochs=1 --name tiny",
    );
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
    let (data, run, project) = (&tiny.data, &tiny.run, tiny.root.join("runs"));
    let (code, lines, stderr) = &tiny.train;
    assert!(*code == 0 && stderr.contains("epoch 1/1"), "{stderr}");
    let events: Vec<&str> = lines.iter().map(|l| vs(&l["event"])).collect();
    assert_eq!(
        (events.first(), &lines[0]["status"], events.iter().filter(|e| **e == "epoch").count()),
        (Some(&"status"), &json!("running"), 1)
    );
    assert!(events.contains(&"step") && events.contains(&"log"));
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "status": "completed", "epochs_completed": 1}));
    assert_files(
        run,
        &["config.json", "metrics.jsonl", "weights/last.folo", "weights/best.folo", "samples/epoch_001.json"],
    );
    for name in "labels.png train_batch0.jpg results.png PR_curve.png F1_curve.png confusion_matrix.png confusion_matrix_normalized.png".split_whitespace() {
        assert!(folo_data::read_image(&run.join(name)).is_ok(), "{name}");
    }
    assert!(!vs(&done["run_dir"]).contains('\\') && !vs(&done["weights"]["best"]).contains('\\'));
    lines.iter().for_each(assert_no_f32_noise);

    let last = run.join("weights/last.folo");
    let img8 = tiny.images.join("000008.png");
    let t = Cli::new("cli-engine-e2e").cpu().with(&[&tiny.best, data, &tiny.images, &last, &img8, &project]);

    // Resume a finished run: refused with shell-safe quoting (#314).
    let spaced = t.join("run with space/weights");
    std::fs::create_dir_all(&spaced).unwrap();
    for f in ["last.folo", "best.folo"] {
        std::fs::copy(run.join("weights").join(f), spaced.join(f)).unwrap();
    }
    use folo_api::json::path as jp;
    let (code, lines, stderr) =
        Cli::bare().cpu().with(&[&spaced.join("last.folo")]).run("train --resume {0}");
    let cmd = format!(
        "folo train --model \"{}\" --data \"{}\" --epochs <n>",
        jp(spaced.join("best.folo")),
        jp(data)
    );
    assert!(
        code == 1 && vs(&lines.last().unwrap()["error"]["hint"]).ends_with(&cmd) && stderr.contains(&cmd)
    );

    // val + predict + `--save` + timing precision.
    let vlines = t.lines("val --model {0} --data {1} --workers 1");
    assert_eq!(vlines.len(), 1);
    assert_match(
        &vlines[0],
        json!({"imgsz": 64, "images": 4, "split": "val", "device": "cpu", "score": "none"}),
    );

    let plines = t.lines("predict --model {0} {2} --save @pred --conf 0.01");
    let preds = events_of(&plines, "prediction");
    assert_eq!(preds.len(), 4);
    for p in &preds {
        assert_match(p, json!({"image": {"width": 64, "height": 64}}));
        assert!(vf(&p["timing"]["total_ms"]) > 0.0 && PathBuf::from(vs(&p["saved"])).is_file());
    }
    let done = plines.last().unwrap();
    assert_match(done, json!({"event": "done", "first_timing": preds[0]["timing"]}));
    let rest: f64 = preds[1..].iter().map(|p| vf(&p["timing"]["total_ms"])).sum();
    assert!((vf(&done["mean_timing"]["total_ms"]) - rest / 3.0).abs() < 1e-3);

    t.usage("predict --model {0} {2} --save {2}");
    std::fs::create_dir_all(t.join("other")).unwrap();
    std::fs::copy(&img8, t.join("other/000008.png")).unwrap();
    t.ok("predict --model {0} {4} @other --save @pred2");
    assert_files(&t.join("pred2"), &["000008.png", "000008_2.png"]);

    // export: fused f16, auto-numbering, concurrent exports, invalid weights, ONNX, hardlinks, case collisions.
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

    Cli::bare().with(&[&data.join("data.yaml")]).err_msg(
        1,
        "invalid_weights",
        "is not a .folo weights file",
        "export --model {0}",
    );
    let r = t.ok("export --model @weights/best.folo --format onnx");
    assert_match(&r, json!({"format": "onnx", "opset": 17, "imgsz": 64}));
    assert_eq!(r["inputs"][0], json!({"name": "images", "dtype": "float", "shape": [1, 3, 64, 64]}));
    let r2 = t.ok("export --model @weights/best.folo --format onnx --half --decode --dynamic");
    assert_eq!(
        r2["outputs"][0],
        json!({"name": "detections", "dtype": "float16", "shape": ["batch", "anchors", 6]})
    );
    t.usages(&[
        "export --model {0} --half",
        "export --model @weights/best.folo --output @weights/../weights/best.folo",
    ]);

    // Invalid config hint names command; unknown future setting names update version; missing GPU exits 3.
    assert!(
        vs(&t.bad("train --data {1} --project {5} --imgsz 100 --name bad")["hint"])
            .contains("folo describe train --json")
    );
    assert!(!project.join("bad").exists());
    let fut = t.join("future.folo");
    std::fs::copy(&tiny.best, &fut).unwrap();
    edit_folo_meta(&fut, |meta| {
        let mut config: Value = serde_json::from_str(vs(&meta["folo.config"])).unwrap();
        config["from_the_future"] = json!(true);
        meta.insert("folo.config".into(), Value::String(config.to_string()));
        meta.insert("folo.version".into(), json!("999.0.0"));
    });
    let ef = t.err(1, "invalid_weights", "export --model @future.folo");
    assert!(
        vs(&ef["message"]).contains("unknown setting `from_the_future`")
            && vs(&ef["message"]).ends_with("update to 999.0.0 or newer")
            && ef["hint"].is_null()
    );

    let eg = Cli::bare().with(&[data, &project]).err(
        3,
        "device_not_found",
        "train --data {0} --project {1} --imgsz 64 --device gpu:7 --name nogpu",
    );
    assert!(vs(&eg["hint"]).contains("cpu") && !project.join("nogpu").exists());
}

#[test]
fn quantize_then_int8_val_and_predict() {
    let tiny = tiny_run();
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
    assert!(vu(&r["boundaries"]) > 50);

    t.exists("quantize --model {0} --data {1} --output @tiny-int8.folo");
    t.usage("quantize --model {0} --data {1} --imgsz 100");
    let r = t.ok("quantize --model {0} --data {1} --output @mse-int8.folo --images 2 --method mse");
    assert_eq!((r["method"].as_str(), r["tail"].as_f64()), (Some("mse"), None));

    assert_match(
        &t.ok("val --model @tiny-int8.folo --data {1} --precision int8"),
        json!({"dtype": "int8", "device": "cpu"}),
    );
    assert_eq!(t.lines("predict --model @tiny-int8.folo {2} --precision int8")[0]["dtype"], "int8");
    assert!(
        vs(&t.err(1, "invalid_weights", "predict --model {0} {2} --precision int8")["hint"])
            .contains("folo quantize")
    );
    t.usage("predict --model @tiny-int8.folo {2} --precision int8 --device gpu:0");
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

fn train_until_stopped(t: &Cli, spec: &str, run: &str) -> Vec<Value> {
    let deadline = Instant::now() + STOP_DEADLINE;
    let pipe = JsonPipe::with_stdin(&mut t.cmd(&format!("train {spec}"), true), std::process::Stdio::null());
    let (mut records, mut asked) = (Vec::new(), false);
    while let Some(v) = pipe.try_next_within(deadline.saturating_duration_since(Instant::now())) {
        if v["event"] == "epoch" && !asked {
            assert_eq!(t.ok(&format!("stop {run}"))["event"], "stop_requested");
            asked = true;
        }
        records.push(v);
    }
    pipe.finish(0);
    records
}

fn set_train_key(path: &Path, key: &str, value: Value) {
    edit_folo_meta(path, |meta| {
        let mut train: Value = serde_json::from_str(vs(&meta["folo.train"])).unwrap();
        train[key] = value;
        meta.insert("folo.train".into(), Value::String(train.to_string()));
    });
}

#[test]
fn stop_resume_epoch_events_format_and_device_preservation() {
    let t = Cli::new("cli-stop-resume").cpu();
    let data = t.join("both");
    write_synth_yolo(&data, 16, 64, &["circle", "square"], 42, 0.25);

    // 1. Stop active run, reject duplicate stop / mismatched epochs, resume with --json-events epoch.
    let run = t.join("runs/long");
    let records = train_until_stopped(
        &t,
        &format!(
            "--data @both --project @runs --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --workers 1 --name long"
        ),
        "@runs/long",
    );
    let finished = vu(&records.last().unwrap()["epochs_completed"]);
    assert!(records.last().unwrap()["status"] == "stopped" && finished >= 1 && !run.join("stop").exists());
    t.err(1, "run_not_active", "stop @runs/long");
    t.err(3, "run_not_found", "stop @both");
    t.err_msg(
        2,
        "invalid_config",
        &format!("--epochs 9 differs from the run's {UNSTOPPED_EPOCHS}"),
        "train --resume @runs/long/weights/last.folo --epochs 9",
    );
    let lines = train_until_stopped(
        &t,
        &format!(
            "--resume @runs/long/weights/last.folo --epochs {UNSTOPPED_EPOCHS} --batch 4 --json-events epoch"
        ),
        "@runs/long",
    );
    assert!(
        lines.iter().all(|l| l["event"] != "step")
            && vu(&lines.last().unwrap()["epochs_completed"]) > finished
    );

    // 2. Resume preserves saved device (and rejects missing device until overridden).
    let last = run.join("weights/last.folo");
    set_train_key(&last, "device", json!("gpu:7"));
    Cli::at(&*t).err(3, "device_not_found", "train --resume @runs/long --json-events epoch");
    let resumed_dev = train_until_stopped(
        &Cli::at(&*t),
        "--resume @runs/long/weights/last.folo --device cpu --json-events epoch",
        "@runs/long",
    );
    assert!(
        resumed_dev.last().unwrap()["status"] == "stopped"
            && resumed_dev.iter().any(|l| l["event"] == "epoch")
    );

    // 3. Explicit --format coco overrides YOLO labels and survives resume.
    t.ok("dataset convert @both @conv --to coco");
    std::fs::create_dir_all(data.join("annotations")).unwrap();
    for e in std::fs::read_dir(t.join("conv/annotations")).unwrap().flatten() {
        let txt = std::fs::read_to_string(e.path()).unwrap().replace("\"circle\"", "\"ring\"");
        std::fs::write(data.join("annotations").join(e.file_name()), txt).unwrap();
    }
    let train_one =
        |spec: &str| train_until_stopped(&t, &format!("--workers 1 {spec}"), "@runs/coco").pop().unwrap();
    assert_eq!(
        train_one(&format!(
            "--data @both --project @runs --format coco --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --name coco"
        ))["status"],
        "stopped"
    );
    assert_eq!(
        common::read_json::<Value>(&t.join("runs/coco/config.json"))["classes"],
        json!(["ring", "square"])
    );
    set_train_key(&t.join("runs/coco/weights/last.folo"), "data_format", json!("auto"));
    assert_eq!(train_one("--resume @runs/coco/weights/last.folo --format coco")["status"], "stopped");
}
