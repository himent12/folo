//! Integration tests for `folo predict --preset / --budget-ms / --square`, `folo val --preset`,
//! and `folo profile`.

use folo_vision::model::HeadMode;
use serde_json::json;

use super::common::{
    Cli, assert_match, assert_near, described_arg, fastest_preset, read_json, save_coco_model,
    save_tiny_v2_model, varr, vf, write_rgb,
};
use super::{first_file, tiny_run};

#[test]
fn presets_resolve_checkpoint_aware_defaults_and_respect_overrides_in_val_and_predict() {
    let tiny = tiny_run();
    let img = first_file(&tiny.images);
    let t = Cli::new("cli-presets-coco").cpu().with(&[&tiny.best, &tiny.data, &img]);

    // Custom 2-class o2m checkpoint: fast -> plain NMS, balanced -> SEBF only, accurate -> SEBF + dfl-loop.
    let v_fast = t.ok("val --model {0} --data {1} --workers 1 --preset fast");
    let want = json!({"preset": "fast", "effective": {"checkpoint_profile": "custom_o2m", "fusion": "none", "score": "none", "refine_edges": false, "rect": false, "multi_label": true}});
    assert_match(&v_fast, want);
    assert_near(&v_fast["effective"]["conf"], 0.001, 1e-6);
    assert_near(&v_fast["effective"]["iou"], 0.70, 1e-6);

    for (flags, preset, score, iou) in
        [("", "balanced", "none", None), ("--preset accurate", "accurate", "dfl-loop", Some(0.78))]
    {
        let r = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 {flags}"));
        let w =
            json!({"preset": preset, "fusion": "sebf", "score": score, "effective": {"refine_edges": false}});
        assert_match(&r, w);
        if let Some(iou) = iou {
            assert_near(&r["effective"]["iou"], iou, 1e-6);
        }
    }

    // Predict keeps predict task defaults and honors --square + --iou overrides.
    let p_bal = t.ok("predict --model {0} {2}");
    let want = json!({"preset": "balanced", "effective": {"task": "predict", "rect": true, "multi_label": false, "fusion": "sebf", "score": "none"}});
    assert_match(&p_bal, want);
    assert_near(&p_bal["effective"]["conf"], 0.25, 1e-6);

    let p_sq = t.ok("predict --model {0} {2} --preset accurate --square --score none --fusion none");
    assert_match(&p_sq["effective"], json!({"rect": false, "fusion": "none", "score": "none"}));
    assert_near(&p_sq["effective"]["iou"], 0.70, 1e-6);
    let ovs = varr(&p_sq["effective"]["overrides"]);
    assert!(["rect", "fusion", "score"].iter().all(|k| ovs.iter().any(|v| v == k)), "{ovs:?}");
    // --rect is what detectors do anyway.
    let p_rect = t.ok("predict --model {0} {2} --rect");
    assert_match(&p_rect["effective"], json!({"rect": true, "overrides": ["rect"]}));

    // Verified COCO 80-class o2m vs unmarked 80-class vs o2o checkpoints.
    save_coco_model(&t.join("coco-n.folo"), HeadMode::O2m, 64, 19, true, true);
    save_coco_model(&t.join("custom-80.folo"), HeadMode::O2m, 64, 19, false, true);
    save_coco_model(&t.join("coco-o2o.folo"), HeadMode::O2o, 64, 19, true, true);
    write_rgb(&t.join("sample.png"), 96, 64, [110, 90, 70]);

    let w = json!({"checkpoint_profile": "custom_o2m", "fusion": "sebf", "score": "dfl-loop", "refine_edges": false});
    assert_match(&t.ok("predict --model @custom-80.folo @sample.png --preset accurate")["effective"], w);

    for (src, out, profile, score, refine) in [
        ("@coco-n.folo", "@coco-n-f16.folo", "coco_o2m", "dfl-rank", true),
        ("@custom-80.folo", "@custom-80-f16.folo", "custom_o2m", "dfl-loop", false),
    ] {
        t.ok(&format!("export --model {src} --format folo-f16 --output {out}"));
        let w = json!({"checkpoint_profile": profile, "score": score, "refine_edges": refine});
        assert_match(&t.ok(&format!("predict --model {out} @sample.png --preset accurate"))["effective"], w);
    }

    let c_bal = t.ok("predict --model @coco-n.folo @sample.png");
    let w = json!({"checkpoint_profile": "coco_o2m", "fusion": "sebf", "score": "dfl-rank", "refine_edges": false});
    assert_match(&c_bal["effective"], w);
    assert_near(&c_bal["effective"]["iou"], 0.78, 1e-6);

    let w = json!({"refine_edges": true, "effective": {"refine_edges": true, "score": "dfl-rank"}});
    assert_match(&t.ok("predict --model @coco-n.folo @sample.png --preset accurate"), w);
    let c_no_edges = t.ok("predict --model @coco-n.folo @sample.png --preset accurate --no-refine-edges");
    assert!(c_no_edges.get("refine_edges").is_none() && c_no_edges["effective"]["refine_edges"] == false);

    let c_tta = t.ok(
        "predict --model @coco-n.folo @sample.png --preset accurate --tta --tta-scales 1.0 --no-tta-hflip",
    );
    assert_eq!(c_tta["effective"]["refine_edges"], false);
    assert!(varr(&c_tta["effective"]["notes"]).iter().any(|n| n.as_str().is_some_and(|s| s.contains("TTA"))));

    let w = json!({"checkpoint_profile": "o2o", "head": "o2o", "fusion": "none", "refine_edges": false});
    assert_match(&t.ok("predict --model @coco-o2o.folo @sample.png --preset accurate")["effective"], w);
}

#[test]
fn predict_multi_label_keeps_both_classes_per_anchor_only_when_requested() {
    let t = Cli::new("cli-predict-multi-label").cpu();
    save_tiny_v2_model(&t.join("model.folo"), &["cat", "dog"], 64, 19);
    write_rgb(&t.join("sample.png"), 64, 64, [110, 90, 70]);

    // No confidence filtering or suppression. Strides 8, 16 and 32 give 84 anchors.
    let cmd = "predict --model @model.folo @sample.png --preset fast --conf 0 --iou 1";
    let single = t.lines(cmd);
    let multi = t.lines(&format!("{cmd} --multi-label"));
    assert_eq!(varr(&single[0]["boxes"]).len(), 84);
    let boxes = varr(&multi[0]["boxes"]);
    for class in [0, 1] {
        assert_eq!(boxes.iter().filter(|b| b["class"] == class).count(), 84);
    }
    for (lines, enabled) in [(&single, false), (&multi, true)] {
        let effective = &lines.last().unwrap()["effective"];
        assert_eq!(effective["multi_label"], enabled);
        assert_eq!(varr(&effective["overrides"]).iter().any(|v| v == "multi_label"), enabled);
    }
}

#[test]
fn profile_command_and_predict_budget_ms_measure_and_recommend_presets() {
    let tiny = tiny_run();
    let img = first_file(&tiny.images);
    let t = Cli::new("cli-presets-thresholds").cpu().with(&[&tiny.best, &tiny.data, &img]);

    for (flags, flag) in [
        ("--budget-ms 0", "--budget-ms"),
        ("--budget-ms -5", "--budget-ms"),
        ("--budget-ms=-5", "--budget-ms"),
        ("--conf 1.5", "--conf"),
        ("--max-det 0", "--max-det"),
        ("--imgsz 33", "--imgsz"),
        ("--warmup 999", "--warmup"),
        ("--repeats 0", "--repeats"),
    ] {
        t.err_msg(2, "invalid_config", flag, &format!("profile --model none.folo {flags}"));
    }
    t.bad("predict --model none.folo a.jpg --budget-ms 0");
    t.err(3, "path_not_found", "profile --model {0} --image missing-image.png");

    let desc = t.ok("describe profile");
    assert!(desc["path"] == "folo profile" && described_arg(&desc, "max_det")["default"] == "300");
    for cmd in ["describe val", "describe predict"] {
        assert_eq!(described_arg(&t.ok(cmd), "fusion_iou")["default"], "0.75");
    }
    let pdesc = t.ok("describe predict");
    let conflicts = varr(&described_arg(&pdesc, "budget_ms")["conflicts_with"]);
    assert!(["--thresholds", "--track"].iter().all(|f| conflicts.iter().any(|v| v == f)), "{conflicts:?}");

    let paired = t.ok("predict --model {0} {2} --imgsz 64 --paired-imgsz 64");
    assert_eq!(paired["effective"]["rect"], false);
    assert_near(&paired["effective"]["fusion_iou"], 0.75, 1e-6);
    assert_eq!(
        t.ok("val --model {0} --data {1} --workers 1 --imgsz 64 --fit-area")["effective"]["rect"],
        true
    );

    let rep = t.ok(
        "profile --model {0} --image {2} --imgsz 64 --warmup 1 --repeats 2 --budget-ms 10000 --preset fast",
    );
    let want = json!({"probe_source": "image", "recommended": "accurate", "selected": "fast", "overridden": true, "meets_budget": true});
    assert_match(&rep, want);
    assert_eq!(varr(&rep["presets"]).len(), 3);

    let tight = t.ok("profile --model {0} --imgsz 64 --warmup 1 --repeats 2 --budget-ms 0.0001 --task val");
    let want = json!({"task": "val", "recommended": fastest_preset(&tight), "meets_budget": false});
    assert_match(&tight, want);
    assert!(tight["reason"].as_str().is_some_and(|r| r.contains("0.0001")));

    let lines = t.lines("predict --model {0} {2} --imgsz 64 --budget-ms 10000");
    assert_match(&lines[0], json!({"event": "profile", "profile": {"recommended": "accurate"}}));
    let done = json!({"event": "done", "preset": "accurate", "effective": {"score": "dfl-loop"}});
    assert_match(lines.last().unwrap(), done);

    let ov = t.lines("predict --model {0} {2} --imgsz 64 --budget-ms 10000 --preset fast --multi-label");
    let want = json!({"recommended": "accurate", "selected": "fast", "overridden": true});
    assert_match(&ov[0]["profile"], want);
    let presets = varr(&ov[0]["profile"]["presets"]);
    assert_eq!(presets.len(), 3);
    for preset in presets {
        assert_eq!(preset["effective"]["multi_label"], true);
    }
    assert_match(ov.last().unwrap(), json!({"preset": "fast", "effective": {"multi_label": true}}));

    t.ok("val --model {0} --data {1} --save-thresholds @cal.json --workers 1 --imgsz 64 --preset balanced");
    let saved_thr: serde_json::Value = read_json(&t.join("cal.json"));
    assert_eq!(saved_thr["calibration_settings"]["score"], "none");

    let mis = t.ok("predict --model {0} --thresholds @cal.json {2} --imgsz 64 --preset accurate");
    let msg = mis["thresholds"]["mismatch"].as_str().unwrap();
    assert!(msg.contains("dfl-loop") && msg.contains("--head o2m --fusion sebf --score none"));
    assert!(
        varr(&mis["effective"]["notes"]).iter().any(|n| n.as_str().is_some_and(|s| s.contains("dfl-loop")))
    );
    assert_near(&mis["effective"]["conf"], vf(&saved_thr["global"]["best_conf"]), 1e-6);

    let fus =
        t.ok("predict --model {0} --thresholds @cal.json {2} --imgsz 64 --preset balanced --fusion none");
    assert!(fus["thresholds"]["mismatch"].as_str().is_some_and(|m| m.contains("fusion `none`")));
}
