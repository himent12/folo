//! Integration tests for `folo omni detect --track` / `--track-buffer`, `folo omni bench --baseline`,
//! and `folo describe omni` coverage of the new tracking & baseline flags.

mod common;

use crate::common::{
    Cli, assert_describe_has, assert_match, described_arg, events_of, read_json, varr, vf, vmap_str, vu,
    write_rgb,
};
use folo_bench::omni::TrackerComparisonReport;
use serde_json::json;

#[test]
fn describe_omni_includes_track_and_baseline_flags() {
    let detect = assert_describe_has(&["omni", "detect"], "args", &["track", "track_buffer"]);
    assert_match(described_arg(&detect, "track_buffer"), json!({"requires": ["--track"]}));
    assert_eq!(described_arg(&detect, "track_buffer")["bounds"]["minimum"], 0);

    let bench = assert_describe_has(&["omni", "bench"], "args", &["baseline", "detector"]);
    let vals = vmap_str(&described_arg(&bench, "baseline")["possible_values"], "value");
    assert_eq!(vals, ["none", "tracker", "copy-last"]);
}

#[test]
fn omni_detect_track_and_bench_baseline_tracker_smoke() {
    let t = Cli::omni("cli-omni-track-bench", "tiny_omni.folo", "breakout");
    write_rgb(&t.join("frames/0000.png"), 32, 32, [60, 140, 210]);
    write_rgb(&t.join("frames/0001.png"), 32, 32, [60, 140, 210]);
    let lines = t.lines("omni detect --model @tiny_omni.folo --frames @frames --track --track-buffer 12 --conf 0.001 --iou 0.7 --device cpu");
    let fevs = events_of(&lines, "frame");
    assert_eq!(fevs.len(), 2);
    for fe in &fevs {
        let trs = varr(&fe["tracks"]);
        assert!(!trs.is_empty() && vu(&trs[0]["track_id"]) >= 1 && vu(&trs[0]["age"]) >= 1);
        assert!(vu(&trs[0]["hits"]) >= 1 && vf(&trs[0]["x2"]) > vf(&trs[0]["x1"]));
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "mode": "temporal", "tracked": true}));
    assert!(vu(&done["unique_tracks"]) >= 1 && done["tracks"].is_array());

    let raw = t.ok("omni bench --model @tiny_omni.folo --out @h2h.json --env breakout --episodes 1 --horizon 3 --stress occlusion:2,sustained_occlusion:2 --counterfactual-pairs 1 --baseline tracker --denoise-steps 1 --device cpu --seed 5");
    let cmp: TrackerComparisonReport = serde_json::from_value(raw).unwrap();
    assert!(cmp.env_name == "breakout" && cmp.baseline.entry_name.ends_with("+bytetrack"));
    assert!(cmp.omni.report.stress_detection.len() == 2 && cmp.baseline.object_acs_accuracy == Some(0.0));
    assert_eq!(cmp.omni.report.stress_detection[1].condition, "sustained_occlusion");
    let saved: TrackerComparisonReport = read_json(&t.join("h2h.json"));
    assert_eq!(saved.omni.report.fingerprint, cmp.omni.report.fingerprint);

    t.bad("omni bench --model @tiny_omni.folo --detector @tiny_omni.folo --env breakout --episodes 1 --horizon 1 --stress none --device cpu");
}
