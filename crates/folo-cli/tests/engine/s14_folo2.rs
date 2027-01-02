//! End-to-end `folo2` (`folo2-n`..`folo2-x`) parity across `describe`, `train`, `val`, `predict`, `export`,
//! `quantize` + `--precision int8`, and stop/resume.

use serde_json::{Value, json};

use super::common::{
    Cli, assert_match, described_arg, events_of, first_event, folo_cmd, read_folo_meta, run_cmd, varr, vf,
    vmap_str, vs, vu, write_synth_yolo,
};
use super::{UNSTOPPED_EPOCHS, assert_no_f32_noise, first_file, train_until_stopped};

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
    let names = vmap_str(&doc_j["architectures"], "arch");
    for want in [
        "folo-n", "folo-s", "folo-m", "folo-l", "folo-x", "folo2-n", "folo2-s", "folo2-m", "folo2-l",
        "folo2-x",
    ] {
        assert!(names.contains(&want), "missing {want}");
    }
    for e in archs {
        assert!(e["family"].is_string() && e["scale"].is_string() && vf(&e["depth"]) > 0.0);
        assert!(vf(&e["width"]) > 0.0 && vu(&e["max_channels"]) > 0);
    }
    assert!(vs(&described_arg(&Cli::bare().ok("describe train"), "model")["help"]).contains("folo2-n"));
}

#[test]
fn folo2_train_val_predict_export_and_resume_end_to_end() {
    let t = Cli::new("cli-folo2").cpu();
    let (data, project) = (t.join("shapes"), t.join("runs"));
    write_synth_yolo(&data, 8, 64, &["circle", "square"], 14, 0.25);

    let lines = t.lines("train --data @shapes --project @runs --model folo2-n --imgsz 64 --batch auto --epochs 1 --workers 1 --close-mosaic 1 --name v2-auto");
    lines.iter().for_each(assert_no_f32_noise);
    assert_eq!(first_event(&lines, "auto_batch")["fallback"], "cpu");
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "status": "completed", "epochs_completed": 1, "auto_batch": {"fallback": "cpu"}}),
    );
    assert_eq!(
        read_folo_meta(&t.join("runs/v2-auto/weights/best.folo")).get("folo.arch").map(String::as_str),
        Some("folo2-n")
    );

    // An unsupported size policy must fail before inspecting a dataset or input image.
    t.bad_msgs(&[
        ("auto-size", "val --model @runs/v2-auto/weights/best.folo --data unused --batch 1 --auto-size"),
        ("auto-size", "predict --model @runs/v2-auto/weights/best.folo unused.jpg --auto-size"),
    ]);

    let v = t
        .ok("val --model @runs/v2-auto/weights/best.folo --data @shapes --workers 1 --diagnostics --worst 2");
    assert_match(
        &v,
        json!({"imgsz": 64, "images": 2, "device": "cpu", "diagnostics": {"images_diagnosed": 2}}),
    );
    assert!(vf(&v["map50"]) >= 0.0);

    let first_img = first_file(&data.join("images/val"));
    let t = t.with(&[&first_img]);
    for flags in
        ["--conf 0.01", "--conf 0.01 --tile 32 --tile-overlap 0.2", "--conf 0.01 --tta --tta-scales 1.0"]
    {
        let l = t.lines(&format!("predict --model @runs/v2-auto/weights/best.folo {{0}} {flags}"));
        assert_eq!((&l[0]["event"], &l.last().unwrap()["event"]), (&json!("prediction"), &json!("done")));
    }
    let l = t.lines("predict --model @runs/v2-auto/weights/best.folo @shapes/images/val --conf 0.01 --track");
    let preds = events_of(&l, "prediction");
    assert!(preds.len() == 2 && preds[0]["frame_index"] == 0 && preds[1]["frame_index"] == 1);
    assert_eq!(l.last().unwrap()["tracked"], true);

    for (fmt, name, dtype, fused, check_predict) in [
        ("folo-f16", "v2-f16.folo", "f16", true, true),
        ("folo", "v2-fused.folo", "f32", true, true),
        ("weights", "v2-weights.folo", "f32", false, false),
    ] {
        let r =
            t.ok(&format!("export --model @runs/v2-auto/weights/best.folo --output @{name} --format {fmt}"));
        assert_match(&r, json!({"arch": "folo2-n", "dtype": dtype, "fused": fused}));
        let meta = read_folo_meta(&t.join(name));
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
            t.ok(&format!("predict --model @{name} {{0}}"));
        }
    }

    let ft = t.ok("train --weights @v2-weights.folo --data @shapes --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 1 --close-mosaic 1 --name v2-ft");
    assert_eq!(ft["status"], "completed");
    assert_eq!(
        read_folo_meta(&t.join("runs/v2-ft/weights/best.folo")).get("folo.arch").map(String::as_str),
        Some("folo2-n")
    );

    let r = t.ok("export --model @runs/v2-auto/weights/best.folo --output @v2-decoded.onnx --format onnx --decode --dynamic-batch");
    assert_match(&r, json!({"arch": "folo2-n", "decode": true, "dynamic_batch": true}));
    let onnx_s = String::from_utf8_lossy(&std::fs::read(t.join("v2-decoded.onnx")).unwrap()).into_owned();
    assert!(onnx_s.contains("\"0\":\"circle\"") && onnx_s.contains("\"1\":\"square\""));

    let r = t.ok(
        "quantize --model @runs/v2-auto/weights/best.folo --data @shapes --output @v2-int8.folo --images 4",
    );
    assert!(vu(&r["boundaries"]) > 10 && r["f32_policy"] == "auto");
    assert_match(
        &t.ok("val --model @v2-int8.folo --data @shapes --precision int8"),
        json!({"dtype": "int8", "device": "cpu"}),
    );
    assert_eq!(t.lines("predict --model @v2-int8.folo {0} --precision int8")[0]["dtype"], "int8");

    let r = t.ok("quantize --model @runs/v2-auto/weights/best.folo --data @shapes --output @v2-int8-explicit.folo --images 2 --f32-policy none --f32-conv neck.out5.cv2 --f32-conv backbone.stem.conv");
    assert_eq!(r["f32_convs"], json!(["neck.out5.cv2", "backbone.stem.conv"]));
    t.usage("quantize --model @runs/v2-auto/weights/best.folo --data @shapes --output @v2-int8-bad.folo --images 2 --f32-policy none --f32-conv bogus.layer");
    assert!(!t.join("v2-int8-bad.folo").exists());

    let stopped = train_until_stopped(
        &t,
        &format!(
            "--data @shapes --project @runs --model folo2-n --imgsz 64 --batch 4 --epochs {UNSTOPPED_EPOCHS} --workers 1 --close-mosaic 1 --set backbone_layer_decay=0.75 --name v2-long"
        ),
        "@runs/v2-long",
    );
    let finished = vu(&stopped.last().unwrap()["epochs_completed"]);
    assert!(finished >= 1);
    t.bad("train --resume @runs/v2-long/weights/last.folo --model folo-n");
    let last = project.join("v2-long/weights/last.folo");
    let groups = || {
        let meta = read_folo_meta(&last);
        let optim: serde_json::Value = serde_json::from_str(&meta["folo.optim"]).unwrap();
        optim["groups"].clone()
    };
    let before = groups();
    assert!(before.as_array().unwrap().iter().any(|g| g["name"] == "decay.backbone.4"));
    let resumed = train_until_stopped(
        &t,
        "--resume @runs/v2-long/weights/last.folo --model folo2-n --json-events epoch",
        "@runs/v2-long",
    );
    assert!(vu(&resumed.last().unwrap()["epochs_completed"]) > finished);
    assert_eq!(groups(), before);
}
