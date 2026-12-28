//! Opt-in score rules through the `val` and `predict` commands.

use serde_json::{Value, json};

use super::common::{Cli, assert_match, described_arg, varr, vf, vu};
use super::tiny_run;

#[track_caller]
fn err_both(t: &Cli, flags: &str, exit: i32, code: &str) {
    t.err(exit, code, &format!("val --model {{0}} --data {{1}} {flags}"));
    t.err(exit, code, &format!("predict --model {{0}} {{2}} {flags}"));
}

#[track_caller]
fn conflicts(t: &Cli, base: &str, flags: &[&str]) {
    for f in flags {
        t.usage(&format!("{base} {f}"));
    }
}

#[test]
fn auto_size_accepts_one_canvas_per_image() {
    let t = Cli::bare().cpu();
    let want = json!({"default": "32", "when_present": {"--auto-size": {"default": "1", "bounds": {"minimum": 1, "maximum": 1}}}});
    assert_match(described_arg(&t.ok("describe val"), "batch"), want);
    let common = [
        "--imgsz 640",
        "--fit-area",
        "--paired-imgsz 640",
        "--pyramid-sizes 320,384,448,640",
        "--adaptive-pair",
    ];
    conflicts(&t, "val --model missing.folo --data unused --auto-size", &common);
    conflicts(&t, "predict --model missing.folo unused.jpg --auto-size", &common);
    t.usage("val --model missing.folo --data unused --auto-size --rect");
    t.bad("val --model missing.folo --data unused --auto-size --batch 2");
    conflicts(
        &t,
        "predict --model missing.folo unused.jpg --auto-size",
        &["--tile 512", "--tile-overlap 0.2", "--tta", "--no-tta-hflip"],
    );
}

#[test]
fn auto_size_reports_the_same_trimmed_canvas_in_val_and_predict() {
    let t = Cli::new("cli-auto-size").cpu();
    let names = ["circle", "square"];
    super::save_tiny_model(&t.join("model.folo"), &names, Some(64), 17);
    super::write_synth_yolo(&t.join("dataset"), 2, 64, &names, 5, 0.5);
    let file = super::first_file(&t.join("dataset/images/val"));
    super::common::write_rgb(&file, 640, 80, [34, 65, 119]);
    let t = t.with(&[&file]);

    let out = t.lines("predict --model @model.folo {0} --auto-size");
    let canvas = &out.iter().find(|row| row["event"] == "prediction").unwrap()["selected_canvas"];
    let (w, h) = (vu(&canvas[0]), vu(&canvas[1]));
    assert!(w >= 672 && w.is_multiple_of(32) && h == (w / 8).div_ceil(32) * 32);
    let val = t.ok("val --model @model.folo --data @dataset --auto-size --workers 1");
    assert!(val["imgsz"].is_null());
    let want = json!({
        "auto_size": true, "effective": {"imgsz": 960, "rect": true},
        "canvases": [{"width": w, "height": h, "images": 1}],
        "mean_input_pixels": (w * h) as f64,
    });
    for row in [out.last().unwrap(), &val] {
        assert_match(row, want.clone());
    }
}

#[test]
fn score_consensus_on_val_and_predict() {
    let t = tiny_run().bare();
    assert_eq!(t.ok("val --model {0} --data {1} --workers 1 --score consensus")["score"], "consensus");

    let boxes_of = |extra: &str| {
        let mut out: Vec<(String, f64)> = t
            .lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {extra}"))
            .iter()
            .filter(|l| l["event"] == "prediction")
            .flat_map(|p| {
                let file = p["file"].to_string();
                varr(&p["boxes"]).iter().map(move |b| {
                    let edges = ["x1", "y1", "x2", "y2", "class"].map(|k| b[k].to_string()).join(",");
                    (format!("{file} {edges}"), vf(&b["score"]))
                })
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };
    let (plain, consensus) = (boxes_of(""), boxes_of("--score consensus"));
    assert!(!plain.is_empty() && plain.len() == consensus.len());
    assert!(plain.iter().zip(&consensus).all(|(p, c)| p.0 == c.0 && c.1 <= p.1));
    assert!(plain.iter().zip(&consensus).any(|(p, c)| c.1 < p.1));
}

#[test]
fn feedback_on_val_and_predict() {
    let t = tiny_run().bare();
    for rule in ["dfl-loop", "dfl-rank"] {
        let opts = format!("--fusion sebf --iou 0.78 --max-det 1000 --score {rule}");
        assert_eq!(t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 {opts}"))["score"], rule);
        let out = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {opts}"));
        let mut scores = out
            .iter()
            .filter(|l| l["event"] == "prediction")
            .flat_map(|p| varr(&p["boxes"]))
            .map(|b| vf(&b["score"]))
            .peekable();
        assert!(scores.peek().is_some() && scores.all(|p| (0.0..=1.0).contains(&p)));
    }
}

#[test]
fn one_pass_edges_keep_scores_and_reject_multi_view_flags() {
    let t = tiny_run().bare();
    let args = "--imgsz 64 --max-det 8 --conf 0.001";
    let res = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 --refine-edges {args}"));
    assert!(res["refine_edges"] == true && res.get("rect").is_none());
    for (flag, key) in [("--rect", "rect"), ("--fit-area", "fit_area")] {
        let r = t.ok(&format!("val --model {{0}} --data {{1}} --batch 1 {flag} --refine-edges {args}"));
        assert_match(&r, json!({ key: true, "refine_edges": true, "images": res["images"] }));
    }
    t.usage("val --model {0} --data {1} --fit-area --rect");
    let base = t.lines(&format!("predict --model {{0}} {{2}} {args}"));
    let refined = t.lines(&format!("predict --model {{0}} {{2}} --refine-edges {args}"));
    let fit_ref = t.ok(&format!("predict --model {{0}} {{2}} --fit-area --refine-edges {args}"));
    assert_match(&fit_ref, json!({"fit_area": true, "refine_edges": true}));
    assert!(
        base.last().unwrap().get("refine_edges").is_none() && refined.last().unwrap()["refine_edges"] == true
    );
    assert_eq!(base.len(), refined.len());
    for (a, b) in base[..base.len() - 1].iter().zip(&refined) {
        let (before, after) = (varr(&a["boxes"]), varr(&b["boxes"]));
        assert_eq!(before.len(), after.len());
        assert!(
            before.iter().zip(after).all(|(x, y)| (&x["score"], &x["class"]) == (&y["score"], &y["class"]))
        );
    }
    let vc = [
        "--paired-imgsz 96",
        "--pyramid-sizes 64,96,128,160",
        "--adaptive-pair",
        "--refine-pyramid",
        "--adaptive-pyramid",
    ];
    for base in [
        "predict --model {0} {2} --refine-edges",
        "val --model {0} --data {1} --refine-edges",
        "val --model {0} --data {1} --rect",
        "val --model {0} --data {1} --fit-area",
        "predict --model {0} {2} --fit-area",
    ] {
        conflicts(&t, base, &vc);
    }
    let pm = ["--tta", "--no-tta-hflip", "--tile 128", "--tile-overlap 0.2"];
    for prefix in ["--refine-edges", "--fit-area"] {
        conflicts(&t, &format!("predict --model {{0}} {{2}} {prefix}"), &pm);
    }
}

#[track_caller]
fn assert_view_predictions(result: &Value, records: &[Value]) {
    let done = records.last().unwrap();
    assert_match(done, json!({"images": result["images"], "failed": 0}));
    assert!(vu(&done["boxes"]) > 0);
    for r in &records[..records.len() - 1] {
        let boxes = varr(&r["boxes"]);
        assert!(boxes.len() <= 8 && boxes.iter().all(|b| vf(&b["score"]) > 0.001));
    }
}

#[test]
fn paired_views_on_val_and_predict() {
    let t = tiny_run().bare();
    let opts = "--paired-imgsz 96 --imgsz 64 --max-det 8 --fusion sebf --score dfl-rank";
    let res = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {opts}"));
    assert_match(&res, json!({"paired_imgsz": 96, "imgsz": 64}));
    let records = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {opts}"));
    assert_eq!(records.last().unwrap()["paired_imgsz"], 96);
    assert_view_predictions(&res, &records);
    t.bads(&["val --model {0} --data {1} --paired-imgsz 79", "predict --model {0} {2} --paired-imgsz 8224"]);
    let pc = [
        "--tile 512",
        "--tile-overlap 0.2",
        "--no-tile-full-image",
        "--tile-batch 2",
        "--tile-merge iou",
        "--tta",
        "--tta-scales 1.0",
        "--no-tta-hflip",
    ];
    conflicts(&t, "predict --model {0} {2} --paired-imgsz 96", &pc);
}

#[test]
fn pyramid_views_on_val_and_predict() {
    let t = tiny_run().bare();
    for cmd in ["describe val", "describe predict"] {
        let doc = t.ok(cmd);
        for name in ["refine_pyramid", "adaptive_pyramid", "adaptive_pair"] {
            assert_eq!(described_arg(&doc, name)["requires"], json!(["--pyramid-sizes"]));
        }
    }
    let opts = "--pyramid-sizes 64,96,128,64 --max-det 8 --fusion sebf --score dfl-rank";
    let res = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {opts}"));
    let records = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {opts}"));
    assert_eq!(res["imgsz"], 64);
    for rec in [&res, records.last().unwrap()] {
        assert!(rec["pyramid_sizes"] == json!([64, 96, 128, 64]) && rec["paired_imgsz"].is_null());
        assert!(rec.get("refine_pyramid").is_none());
    }
    assert_view_predictions(&res, &records);

    let scored =
        t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {opts} --refine-pyramid"));
    let images = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {opts} --refine-pyramid"));
    assert_eq!(scored["refine_pyramid"], true);
    assert_match(images.last().unwrap(), json!({"refine_pyramid": true, "failed": 0}));
    assert_eq!(images.len(), records.len());
    assert!(images.iter().zip(&records).any(|(a, b)| a["boxes"].is_array() && a["boxes"] != b["boxes"]));

    err_both(&t, "--refine-pyramid", 2, "usage");
    err_both(&t, "--refine-pyramid --imgsz 64", 2, "usage");
    t.usage("predict --model {0} {2} --refine-pyramid --tta-scales 1.0");
    t.bads(&[
        "val --model {0} --data {1} --pyramid-sizes 64,96,128",
        "predict --model {0} {2} --pyramid-sizes 64,96,128,8224",
    ]);
    conflicts(&t, &format!("val --model {{0}} --data {{1}} {opts}"), &["--paired-imgsz 96", "--imgsz 64"]);
    let pc = ["--paired-imgsz 96", "--imgsz 64", "--tile 32", "--tile-merge iou", "--tta", "--no-tta-hflip"];
    conflicts(&t, &format!("predict --model {{0}} {{2}} {opts}"), &pc);
}

#[test]
fn adaptive_pyramid_reports_fourth_passes_and_rejects_ambiguous_sizes() {
    let t = tiny_run().bare();
    let opts = "--pyramid-sizes 32,64,64,96 --adaptive-pyramid --max-det 8 --conf 0.001";
    let v = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {opts}"));
    let p = t.lines(&format!("predict --model {{0}} {{2}} {opts}"));
    for rec in [&v, p.last().unwrap()] {
        assert_match(rec, json!({"adaptive_pyramid": true, "refine_pyramid": true}));
        assert!(vu(&rec["fourth_view_images"]) <= vu(&rec["images"]));
    }
    err_both(&t, "--adaptive-pyramid", 2, "usage");
    err_both(&t, "--adaptive-pyramid --pyramid-sizes 64,96,128,128", 2, "invalid_config");
    err_both(&t, &format!("{opts} --paired-imgsz 96"), 2, "usage");
    t.usage("predict --model {0} {2} --adaptive-pyramid --tile-overlap 0.2");
}

#[test]
fn adaptive_pair_reports_one_choice_per_image_and_requires_ordered_sizes() {
    let t = tiny_run().bare();
    let opts = "--pyramid-sizes 32,64,96,128 --adaptive-pair --max-det 8 --conf 0.001";
    let v = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {opts}"));
    let p = t.lines(&format!("predict --model {{0}} {{2}} {opts}"));
    for rec in [&v, p.last().unwrap()] {
        assert_match(rec, json!({"adaptive_pair": true, "refine_pyramid": true}));
        let counts = varr(&rec["second_view_images"]);
        assert_eq!((counts.len(), counts.iter().map(vu).sum::<u64>()), (3, vu(&rec["images"])));
        assert!(rec.get("fourth_view_images").is_none());
    }
    let mut total = [0u64; 3];
    for row in &p[..p.len() - 1] {
        total[[64, 96, 128].iter().position(|&s| row["second_imgsz"] == s).unwrap()] += 1;
    }
    assert_eq!(p.last().unwrap()["second_view_images"], json!(total));
    err_both(&t, "--adaptive-pair", 2, "usage");
    err_both(&t, "--adaptive-pair --pyramid-sizes 32,64,64,128", 2, "invalid_config");
    conflicts(&t, &format!("val --model {{0}} --data {{1}} {opts}"), &["--adaptive-pyramid", "--imgsz 64"]);
    conflicts(&t, &format!("predict --model {{0}} {{2}} {opts}"), &["--adaptive-pyramid", "--imgsz 64"]);
    t.usage("predict --model {0} {2} --adaptive-pair --no-tta-hflip");
}

#[test]
fn tta_hflip_on_val_and_predict_single_and_pyramid() {
    let t = tiny_run().bare();
    let v = t.ok("val --model {0} --data {1} --workers 1 --batch 2 --imgsz 64 --max-det 8 --tta-hflip");
    assert_eq!(v["tta_hflip"], true);
    let p = t.ok("predict --model {0} {2} --conf 0.001 --imgsz 64 --max-det 8 --tta-hflip");
    assert_match(&p, json!({"tta_hflip": true, "failed": 0}));
    let opts =
        "--pyramid-sizes 64,96,64,96 --tta-hflip --refine-pyramid --max-det 8 --fusion sebf --score dfl-rank";
    let v_pyr = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 2 {opts}"));
    let p_pyr = t.ok(&format!("predict --model {{0}} {{2}} --conf 0.001 {opts}"));
    let want = json!({"tta_hflip": true, "refine_pyramid": true, "pyramid_sizes": [64, 96, 64, 96]});
    for rec in [&v_pyr, &p_pyr] {
        assert_match(rec, want.clone());
    }
    let tc = ["--tta", "--no-tta-hflip", "--tile 64", "--budget-ms 10"];
    conflicts(&t, "predict --model {0} {2} --tta-hflip", &tc);
}
