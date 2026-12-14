//! Integration tests for `folo omni detect --track` / `--track-buffer`, `folo omni bench --baseline`,
//! and `folo describe omni` coverage of the new tracking & baseline flags.

mod common;

use common::{
    assert_describe_has, assert_match, cmd_err, cmd_json, cmd_ok, s, save_tiny_omni, varr, vs, write_rgb,
};
use folo_bench::omni::TrackerComparisonReport;
use folo_test_support::TestDir;
use serde_json::json;

#[test]
fn describe_omni_includes_track_and_baseline_flags() {
    let detect = assert_describe_has(&["omni", "detect"], "args", &["track", "track_buffer"]);
    let arg = |d: &serde_json::Value, n: &str| {
        varr(&d["args"]).iter().find(|a| vs(&a["name"]) == n).unwrap().clone()
    };
    assert_match(&arg(&detect, "track_buffer"), json!({"requires": ["--track"]}));
    assert_eq!(arg(&detect, "track_buffer")["bounds"]["minimum"], 0);

    let bench = assert_describe_has(&["omni", "bench"], "args", &["baseline", "detector"]);
    let baseline = arg(&bench, "baseline");
    let vals: Vec<&str> = varr(&baseline["possible_values"]).iter().map(|v| vs(&v["value"])).collect();
    assert_eq!(vals, ["none", "tracker", "copy-last"]);
}

#[test]
fn omni_detect_track_and_bench_baseline_tracker_smoke() {
    let dir = TestDir::new("cli-omni-track-bench");
    let model = dir.join("tiny_omni.folo");
    let _ = save_tiny_omni(&model, "breakout", 2, false, true, false, None, 7);

    // 1. `folo omni detect --track --track-buffer 12` over frame directory emits persistent tracks.
    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [60, 140, 210]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [60, 140, 210]);
    let (code, lines, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--track --track-buffer 12 --conf 0.001 --iou 0.7 --device cpu",
    );
    assert_eq!(code, 0, "{stderr}");
    let frame_evs: Vec<_> = lines.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(frame_evs.len(), 2);
    for fe in &frame_evs {
        let trs = varr(&fe["tracks"]);
        assert!(!trs.is_empty(), "conf=0.001 must emit tracked boxes on frame");
        assert!(trs[0]["track_id"].as_u64().unwrap() >= 1);
        assert!(trs[0]["age"].as_u64().unwrap() >= 1);
        assert!(trs[0]["hits"].as_u64().unwrap() >= 1);
        assert!(trs[0]["x2"].as_f64().unwrap() > trs[0]["x1"].as_f64().unwrap());
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "mode": "temporal", "tracked": true}));
    assert!(done["unique_tracks"].as_u64().unwrap() >= 1);
    assert!(done["tracks"].is_array());

    // 2. `folo omni bench --baseline tracker --json` produces a full TrackerComparisonReport.
    let out_json = dir.join("h2h.json");
    let raw = cmd_ok(
        &["omni", "bench", "--model", s(&model), "--out", s(&out_json)],
        "--env breakout --episodes 1 --horizon 3 --stress occlusion:2,sustained_occlusion:2 --counterfactual-pairs 1 --baseline tracker --denoise-steps 1 --device cpu --seed 5",
    );
    let cmp: TrackerComparisonReport = serde_json::from_value(raw).unwrap();
    assert_eq!(cmp.env_name, "breakout");
    assert!(cmp.baseline.entry_name.ends_with("+bytetrack"));
    assert_eq!(cmp.omni.report.stress_detection.len(), 2);
    assert_eq!(cmp.omni.report.stress_detection[1].condition, "sustained_occlusion");
    assert_eq!(cmp.baseline.object_acs_accuracy, Some(0.0));
    let saved: TrackerComparisonReport =
        serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(saved.omni.report.fingerprint, cmp.omni.report.fingerprint);

    // 3. `--detector` without `--baseline tracker` is cleanly rejected as invalid_config.
    cmd_err(
        &["omni", "bench", "--model", s(&model), "--detector", s(&model)],
        "--env breakout --episodes 1 --horizon 1 --stress none --device cpu",
        2,
        "invalid_config",
    );
}
