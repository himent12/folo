//! End-to-end `folo2` (`folo2-n`..`folo2-x`) parity across `describe`, `train`, `val`, `predict`, `export`,
//! `quantize` + `--precision int8`, and stop/resume.

use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{argv, assert_match, folo_cmd, read_folo_meta, run_cmd, s, varr, vs, write_synth_yolo};
use super::{
    UNSTOPPED_EPOCHS, assert_no_f32_noise, first_file, run_err, run_last, run_ok, train_until_stopped,
};

#[test]
fn describe_surfaces_folo2_architectures() {
    let ((cj, tj, _), (ch, th, _)) = (
        run_cmd(folo_cmd().args(["describe", "--json", "--no-mcp-tools"])),
        run_cmd(folo_cmd().args(["describe", "--no-mcp-tools"])),
    );
    assert!(cj == 0 && ch == 0 && tj.lines().count() == 1 && th.lines().count() > 20);
    let (doc_j, doc_h): (Value, Value) =
        (serde_json::from_str(&tj).unwrap(), serde_json::from_str(&th).unwrap());
    assert_eq!(doc_h, doc_j);

    let archs = varr(&doc_j["architectures"]);
    let names: Vec<&str> = archs.iter().map(|a| vs(&a["arch"])).collect();
    for expected in [
        "folo-n", "folo-s", "folo-m", "folo-l", "folo-x", "folo2-n", "folo2-s", "folo2-m", "folo2-l",
        "folo2-x",
    ] {
        assert!(names.contains(&expected), "missing {expected}");
    }
    for e in archs {
        assert!(e["family"].is_string() && e["scale"].is_string() && e["depth"].as_f64().unwrap() > 0.0);
        assert!(e["width"].as_f64().unwrap() > 0.0 && e["max_channels"].as_u64().unwrap() > 0);
    }

    let desc = run_last(&["describe", "train"], "");
    let m = varr(&desc["args"]).iter().find(|a| a["name"] == "model").unwrap();
    assert!(vs(&m["help"]).contains("folo2-n"));
}

#[test]
fn folo2_train_val_predict_export_and_resume_end_to_end() {
    let root = TestDir::new("cli-folo2");
    let (data, project) = (root.join("shapes"), root.join("runs"));
    let (ds, ps) = (s(&data), s(&project));
    write_synth_yolo(&data, 8, 64, &["circle", "square"], 14, 0.25);

    let fl = "--model folo2-n --imgsz 64 --batch auto --epochs 1 --workers 1 --close-mosaic 1 --name v2-auto";
    let lines = run_ok(&["train", "--data", ds, "--project", ps], fl);
    lines.iter().for_each(assert_no_f32_noise);
    assert_eq!(lines.iter().find(|l| l["event"] == "auto_batch").unwrap()["fallback"], "cpu");
    let exp = json!({"event": "done", "status": "completed", "epochs_completed": 1, "auto_batch": {"fallback": "cpu"}});
    assert_match(lines.last().unwrap(), exp);

    let best = project.join("v2-auto/weights/best.folo");
    let bs = s(&best);
    assert_eq!(read_folo_meta(&best).get("folo.arch").map(String::as_str), Some("folo2-n"));

    // An unsupported size policy must fail before inspecting a dataset or input image.
    for args in [
        &["val", "--model", bs, "--data", "unused", "--batch", "1"][..],
        &["predict", "--model", bs, "unused.jpg"],
    ] {
        let e = run_err(args, "--auto-size", 2, "invalid_config");
        assert!(vs(&e["message"]).contains("auto-size"));
    }

    let v = run_last(&["val", "--model", bs, "--data", ds], "--workers 1 --diagnostics --worst 2");
    assert_match(
        &v,
        json!({"imgsz": 64, "images": 2, "device": "cpu", "diagnostics": {"images_diagnosed": 2}}),
    );
    assert!(v["map50"].as_f64().unwrap() >= 0.0);

    let (val_dir, first_img) = (data.join("images/val"), first_file(&data.join("images/val")));
    let is = s(&first_img);
    for flags in
        ["--conf 0.01", "--conf 0.01 --tile 32 --tile-overlap 0.2", "--conf 0.01 --tta --tta-scales 1.0"]
    {
        let l = run_ok(&["predict", "--model", bs, is], flags);
        assert_eq!((&l[0]["event"], &l.last().unwrap()["event"]), (&json!("prediction"), &json!("done")));
    }
    let l = run_ok(&["predict", "--model", bs, s(&val_dir)], "--conf 0.01 --track");
    let preds: Vec<&Value> = l.iter().filter(|x| x["event"] == "prediction").collect();
    assert!(preds.len() == 2 && preds[0]["frame_index"] == 0 && preds[1]["frame_index"] == 1);
    assert_eq!(l.last().unwrap()["tracked"], true);

    for (fmt, name, dtype, fused, check_predict) in [
        ("folo-f16", "v2-f16.folo", "f16", true, true),
        ("folo", "v2-fused.folo", "f32", true, true),
        ("weights", "v2-weights.folo", "f32", false, false),
    ] {
        let out = root.join(name);
        let r = run_last(&["export", "--model", bs, "--output", s(&out)], &format!("--format {fmt}"));
        assert_match(&r, json!({"arch": "folo2-n", "dtype": dtype, "fused": fused}));
        let meta = read_folo_meta(&out);
        assert!(
            meta.get("folo.arch").map(String::as_str) == Some("folo2-n") && !meta.contains_key("folo.train")
        );
        if fmt == "folo-f16" {
            assert_eq!(meta.get("folo.kind").map(String::as_str), Some("weights"));
        }
        if fmt == "weights" {
            assert!(meta.contains_key("folo.metrics"));
        }
        if check_predict {
            run_ok(&["predict", "--model", s(&out), is], "");
        }
    }

    let w_out = root.join("v2-weights.folo");
    let fl = "--imgsz 64 --batch 4 --epochs 1 --workers 1 --close-mosaic 1 --name v2-ft";
    let ft = run_last(&["train", "--weights", s(&w_out), "--data", ds, "--project", ps], fl);
    assert_eq!(ft["status"], "completed");
    assert_eq!(
        read_folo_meta(&project.join("v2-ft/weights/best.folo")).get("folo.arch").map(String::as_str),
        Some("folo2-n")
    );

    let onnx_out = root.join("v2-decoded.onnx");
    let r = run_last(
        &["export", "--model", bs, "--output", s(&onnx_out)],
        "--format onnx --decode --dynamic-batch",
    );
    assert_match(&r, json!({"arch": "folo2-n", "decode": true, "dynamic_batch": true}));
    let onnx_s = String::from_utf8_lossy(&std::fs::read(&onnx_out).unwrap()).into_owned();
    assert!(onnx_s.contains("\"0\":\"circle\"") && onnx_s.contains("\"1\":\"square\""));

    let v2_int8 = root.join("v2-int8.folo");
    let i8 = s(&v2_int8);
    let r = run_last(&["quantize", "--model", bs, "--data", ds, "--output", i8], "--images 4");
    assert!(r["boundaries"].as_u64().unwrap() > 10 && r["f32_policy"] == "auto");
    assert_match(
        &run_last(&["val", "--model", i8, "--data", ds], "--precision int8"),
        json!({"dtype": "int8", "device": "cpu"}),
    );
    assert_eq!(run_ok(&["predict", "--model", i8, is], "--precision int8")[0]["dtype"], "int8");

    let exp_out = root.join("v2-int8-explicit.folo");
    let fl = "--images 2 --f32-policy none --f32-conv neck.out5.cv2 --f32-conv backbone.stem.conv";
    let r = run_last(&["quantize", "--model", bs, "--data", ds, "--output", s(&exp_out)], fl);
    assert_eq!(r["f32_convs"], json!(["neck.out5.cv2", "backbone.stem.conv"]));
    let bad = root.join("v2-int8-bad.folo");
    let fl = "--images 2 --f32-policy none --f32-conv bogus.layer";
    run_err(&["quantize", "--model", bs, "--data", ds, "--output", s(&bad)], fl, 2, "usage");
    assert!(!bad.exists());

    let long_run = project.join("v2-long");
    let fl = format!(
        "--device cpu --model folo2-n --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --workers 1 --close-mosaic 1 --name v2-long"
    );
    let stopped = train_until_stopped(&argv(&["--data", ds, "--project", ps], &fl), &long_run);
    let finished = stopped.last().unwrap()["epochs_completed"].as_u64().unwrap();
    assert!(finished >= 1);
    let last_ckpt = long_run.join("weights/last.folo");
    run_err(&["train", "--resume", s(&last_ckpt)], "--model folo-n", 2, "invalid_config");
    let a = argv(&["--resume", s(&last_ckpt)], "--model folo2-n --json-events epoch");
    assert!(
        train_until_stopped(&a, &long_run).last().unwrap()["epochs_completed"].as_u64().unwrap() > finished
    );
}
