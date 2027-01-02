//! Integration tests for `folo predict --preset / --budget-ms / --square`, `folo val --preset`,
//! and `folo profile`.

use folo_vision::model::HeadMode;
use serde_json::json;

use super::common::{
    Cli, assert_match, assert_near, fastest_preset, read_json, save_coco_model, save_tiny_v2_model, varr, vf,
    write_rgb,
};
use super::{first_file, tiny_run};

#[test]
fn presets_profile_budget_ms_and_threshold_mismatch_cli() {
    let tiny = tiny_run();
    let img = first_file(&tiny.images);
    let t = Cli::new("cli-presets-all").cpu().with(&[&tiny.best, &tiny.data, &img]);

    // 1. Custom 2-class o2m checkpoint presets, overrides, and `--multi-label`.
    let v_fast = t.ok("val --model {0} --data {1} --workers 1 --preset fast");
    assert_match(
        &v_fast,
        json!({"preset": "fast", "effective": {"checkpoint_profile": "custom_o2m", "fusion": "none", "score": "none", "refine_edges": false, "rect": false, "multi_label": true}}),
    );
    assert_near(&v_fast["effective"]["conf"], 0.001, 1e-6);
    for (flags, preset, score) in [("", "balanced", "none"), ("--preset accurate", "accurate", "dfl-loop")] {
        assert_match(
            &t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 {flags}")),
            json!({"preset": preset, "fusion": "sebf", "score": score}),
        );
    }
    assert_match(
        &t.ok("predict --model {0} {2}"),
        json!({"preset": "balanced", "effective": {"task": "predict", "rect": true, "multi_label": false, "fusion": "sebf"}}),
    );
    let p_sq = t.ok("predict --model {0} {2} --preset accurate --square --score none --fusion none");
    assert_match(&p_sq["effective"], json!({"rect": false, "fusion": "none", "score": "none"}));
    assert!(
        ["rect", "fusion", "score"]
            .iter()
            .all(|k| varr(&p_sq["effective"]["overrides"]).iter().any(|v| v == k))
    );

    // 2. Verified COCO vs unmarked 80-class vs o2o, F16 export preservation, TTA note, `--multi-label`.
    save_coco_model(&t.join("coco-n.folo"), HeadMode::O2m, 64, 19, true, true);
    save_coco_model(&t.join("custom-80.folo"), HeadMode::O2m, 64, 19, false, true);
    save_coco_model(&t.join("coco-o2o.folo"), HeadMode::O2o, 64, 19, true, true);
    write_rgb(&t.join("sample.png"), 96, 64, [110, 90, 70]);
    for (src, out, profile, score, refine) in [
        ("@coco-n.folo", "@coco-n-f16.folo", "coco_o2m", "dfl-rank", true),
        ("@custom-80.folo", "@custom-80-f16.folo", "custom_o2m", "dfl-loop", false),
    ] {
        t.ok(&format!("export --model {src} --format folo-f16 --output {out}"));
        assert_match(
            &t.ok(&format!("predict --model {out} @sample.png --preset accurate"))["effective"],
            json!({"checkpoint_profile": profile, "score": score, "refine_edges": refine}),
        );
    }
    let c_tta = t.ok(
        "predict --model @coco-n.folo @sample.png --preset accurate --tta --tta-scales 1.0 --no-tta-hflip",
    );
    assert!(
        c_tta["effective"]["refine_edges"] == false
            && varr(&c_tta["effective"]["notes"])
                .iter()
                .any(|n| n.as_str().is_some_and(|s| s.contains("TTA")))
    );
    assert_match(
        &t.ok("predict --model @coco-o2o.folo @sample.png --preset accurate")["effective"],
        json!({"checkpoint_profile": "o2o", "head": "o2o", "fusion": "none"}),
    );

    save_tiny_v2_model(&t.join("v2.folo"), &["cat", "dog"], 64, 19);
    write_rgb(&t.join("sq.png"), 64, 64, [110, 90, 70]);
    let single = t.lines("predict --model @v2.folo @sq.png --preset fast --conf 0 --iou 1");
    let multi = t.lines("predict --model @v2.folo @sq.png --preset fast --conf 0 --iou 1 --multi-label");
    assert_eq!((varr(&single[0]["boxes"]).len(), varr(&multi[0]["boxes"]).len()), (84, 168));
    assert_eq!(
        (
            single.last().unwrap()["effective"]["multi_label"].as_bool(),
            multi.last().unwrap()["effective"]["multi_label"].as_bool()
        ),
        (Some(false), Some(true))
    );

    // 3. `profile`, `--budget-ms`, error guards, and threshold calibration mismatch warning.
    for (flags, flag) in [("--budget-ms 0", "--budget-ms"), ("--imgsz 33", "--imgsz")] {
        t.err_msg(2, "invalid_config", flag, &format!("profile --model none.folo {flags}"));
    }
    t.bad("predict --model none.folo a.jpg --budget-ms 0");
    t.err(3, "path_not_found", "profile --model {0} --image missing-image.png");

    let rep = t.ok(
        "profile --model {0} --image {2} --imgsz 64 --warmup 1 --repeats 2 --budget-ms 10000 --preset fast",
    );
    assert_match(
        &rep,
        json!({"probe_source": "image", "recommended": "accurate", "selected": "fast", "overridden": true, "meets_budget": true}),
    );
    let tight = t.ok("profile --model {0} --imgsz 64 --warmup 1 --repeats 2 --budget-ms 0.0001 --task val");
    assert_match(
        &tight,
        json!({"task": "val", "recommended": fastest_preset(&tight), "meets_budget": false}),
    );

    let lines = t.lines("predict --model {0} {2} --imgsz 64 --budget-ms 10000");
    assert_match(&lines[0], json!({"event": "profile", "profile": {"recommended": "accurate"}}));
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "preset": "accurate", "effective": {"score": "dfl-loop"}}),
    );

    t.ok("val --model {0} --data {1} --save-thresholds @cal.json --workers 1 --imgsz 64 --preset balanced");
    let saved_thr: serde_json::Value = read_json(&t.join("cal.json"));
    let mis = t.ok("predict --model {0} --thresholds @cal.json {2} --imgsz 64 --preset accurate");
    assert!(mis["thresholds"]["mismatch"].as_str().unwrap().contains("dfl-loop"));
    assert_near(&mis["effective"]["conf"], vf(&saved_thr["global"]["best_conf"]), 1e-6);
    assert!(t.ok("predict --model {0} --thresholds @cal.json {2} --imgsz 64 --preset balanced --fusion none")["thresholds"]["mismatch"].as_str().unwrap().contains("fusion `none`"));
}
