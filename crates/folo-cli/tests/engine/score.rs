//! Opt-in score rules through the `val` and `predict` commands.

use super::common::s;
use super::{run_ok, tiny_run};

#[test]
fn auto_size_accepts_one_canvas_per_image() {
    let desc = super::run_last(&["describe", "val"], "");
    let batch = super::varr(&desc["args"]).iter().find(|arg| arg["long"] == "--batch").unwrap();
    assert_eq!(batch["default"], "32");
    let rule = &batch["when_present"]["--auto-size"];
    assert_eq!(rule["default"], "1");
    assert_eq!(rule["bounds"], serde_json::json!({"minimum": 1, "maximum": 1}));

    let val = ["val", "--model", "missing.folo", "--data", "unused"];
    let pred = ["predict", "--model", "missing.folo", "unused.jpg"];
    for flag in [
        "--imgsz 640",
        "--fit-area",
        "--paired-imgsz 640",
        "--pyramid-sizes 320,384,448,640",
        "--adaptive-pair",
    ] {
        let flags = format!("--auto-size {flag}");
        super::run_err(&val, &flags, 2, "usage");
        super::run_err(&pred, &flags, 2, "usage");
    }
    super::run_err(&val, "--auto-size --rect", 2, "usage");
    super::run_err(&val, "--auto-size --batch 2", 2, "invalid_config");
    for flag in ["--tile 512", "--tile-overlap 0.2", "--tta", "--no-tta-hflip"] {
        super::run_err(&pred, &format!("--auto-size {flag}"), 2, "usage");
    }
}

#[test]
fn auto_size_reports_the_same_trimmed_canvas_in_val_and_predict() {
    let root = super::TestDir::new("cli-auto-size");
    let model = root.join("model.folo");
    let data = root.join("dataset");
    let names = ["circle", "square"];
    super::save_tiny_model(&model, &names, Some(64), 17);
    super::write_synth_yolo(&data, 2, 64, &names, 5, 0.5);
    let file = super::first_file(&data.join("images/val"));
    super::common::write_rgb(&file, 640, 80, [34, 65, 119]);

    let out = run_ok(&["predict", "--model", s(&model), s(&file)], "--auto-size");
    let image = out.iter().find(|row| row["event"] == "prediction").unwrap();
    let canvas = &image["selected_canvas"];
    let (w, h) = (canvas[0].as_u64().unwrap(), canvas[1].as_u64().unwrap());
    // At 8:1 the longest allowed width always fits. All whole strides of padding disappear.
    assert!(w >= 672 && w.is_multiple_of(32));
    assert_eq!(h, (w / 8).div_ceil(32) * 32);
    let val = super::run_last(&["val", "--model", s(&model), "--data", s(&data)], "--auto-size --workers 1");
    assert!(val["imgsz"].is_null());
    for row in [out.last().unwrap(), &val] {
        assert_eq!(row["auto_size"], true);
        assert_eq!(row["canvases"], serde_json::json!([{"width": w, "height": h, "images": 1}]));
        assert_eq!(row["mean_input_pixels"].as_f64(), Some((w * h) as f64));
    }
}

#[test]
fn score_consensus_on_val_and_predict() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    assert_eq!(
        run_ok(&["val", "--model", s(&best), "--data", s(data)], "--workers 1 --score consensus")[0]["score"],
        "consensus"
    );

    let images = data.join("images/val");
    let boxes_of = |extra: &str| {
        let mut out: Vec<(String, f64)> =
            run_ok(&["predict", "--model", s(&best), s(&images)], &format!("--conf 0.001 {extra}"))
                .iter()
                .filter(|l| l["event"] == "prediction")
                .flat_map(|p| {
                    let file = p["file"].to_string();
                    p["boxes"].as_array().unwrap().iter().map(move |b| {
                        let edges = ["x1", "y1", "x2", "y2", "class"].map(|k| b[k].to_string()).join(",");
                        (format!("{file} {edges}"), b["score"].as_f64().unwrap())
                    })
                })
                .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };
    let (plain, consensus) = (boxes_of(""), boxes_of("--score consensus"));
    assert!(!plain.is_empty() && plain.len() == consensus.len());
    for (p, c) in plain.iter().zip(&consensus) {
        assert!(p.0 == c.0 && c.1 <= p.1, "{c:?} against {p:?}");
    }
    assert!(plain.iter().zip(&consensus).any(|(p, c)| c.1 < p.1));
}

#[test]
fn feedback_on_val_and_predict() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    for rule in ["dfl-loop", "dfl-rank"] {
        let opts = format!("--fusion sebf --iou 0.78 --max-det 1000 --score {rule}");
        let val = run_ok(&["val", "--model", s(&best), "--data", s(data)], &format!("--workers 1 {opts}"));
        assert_eq!(val[0]["score"], rule);
        let images = data.join("images/val");
        let out = run_ok(&["predict", "--model", s(&best), s(&images)], &format!("--conf 0.001 {opts}"));
        let mut scores = out
            .iter()
            .filter(|l| l["event"] == "prediction")
            .flat_map(|p| p["boxes"].as_array().unwrap())
            .map(|b| b["score"].as_f64().unwrap())
            .peekable();
        assert!(scores.peek().is_some());
        assert!(scores.all(|p| (0.0..=1.0).contains(&p)));
    }
}

#[test]
fn one_pass_edges_keep_scores_and_reject_multi_view_flags() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let images = tiny.data.join("images/val");
    let val = ["val", "--model", s(&best), "--data", s(&tiny.data)];
    let pred = ["predict", "--model", s(&best), s(&images)];
    let args = "--imgsz 64 --max-det 8 --conf 0.001";
    let result = run_ok(&val, &format!("--workers 1 --batch 3 --refine-edges {args}"));
    assert_eq!(result[0]["refine_edges"], true);
    assert!(result[0].get("rect").is_none());
    let rect = run_ok(&val, &format!("--batch 1 --rect --refine-edges {args}"));
    assert_eq!(rect[0]["rect"], true);
    assert_eq!(rect[0]["refine_edges"], true);
    assert_eq!(rect[0]["images"], result[0]["images"]);
    let area = run_ok(&val, &format!("--batch 1 --fit-area --refine-edges {args}"));
    assert_eq!(area[0]["fit_area"], true);
    assert_eq!(area[0]["refine_edges"], true);
    assert_eq!(area[0]["images"], result[0]["images"]);
    super::run_err(&val, "--fit-area --rect", 2, "usage");
    let base = run_ok(&pred, args);
    let area = run_ok(&pred, &format!("--fit-area --refine-edges {args}"));
    assert_eq!(area.last().unwrap()["fit_area"], true);
    assert_eq!(area.last().unwrap()["refine_edges"], true);
    let refined = run_ok(&pred, &format!("--refine-edges {args}"));
    assert!(base.last().unwrap().get("refine_edges").is_none());
    assert_eq!(refined.last().unwrap()["refine_edges"], true);
    assert_eq!(base.len(), refined.len());
    for (a, b) in base[..base.len() - 1].iter().zip(&refined) {
        let before = a["boxes"].as_array().unwrap();
        let after = b["boxes"].as_array().unwrap();
        assert_eq!(before.len(), after.len());
        for (x, y) in before.iter().zip(after) {
            assert_eq!(x["score"], y["score"]);
            assert_eq!(x["class"], y["class"]);
        }
    }
    for conflict in [
        "--paired-imgsz 96",
        "--pyramid-sizes 64,96,128,160",
        "--adaptive-pair",
        "--refine-pyramid",
        "--adaptive-pyramid",
    ] {
        let flags = format!("--refine-edges {conflict}");
        super::run_err(&pred, &flags, 2, "usage");
        super::run_err(&val, &flags, 2, "usage");
        super::run_err(&val, &format!("--rect {conflict}"), 2, "usage");
        super::run_err(&val, &format!("--fit-area {conflict}"), 2, "usage");
        super::run_err(&pred, &format!("--fit-area {conflict}"), 2, "usage");
    }
    for conflict in ["--tta", "--no-tta-hflip", "--tile 128", "--tile-overlap 0.2"] {
        super::run_err(&pred, &format!("--refine-edges {conflict}"), 2, "usage");
        super::run_err(&pred, &format!("--fit-area {conflict}"), 2, "usage");
    }
}

#[test]
fn paired_views_on_val_and_predict() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    let images = data.join("images/val");
    let val = ["val", "--model", s(&best), "--data", s(data)];
    let pred = ["predict", "--model", s(&best), s(&images)];
    let opts = "--paired-imgsz 96 --imgsz 64 --max-det 8 --fusion sebf --score dfl-rank";
    let result = run_ok(&val, &format!("--workers 1 --batch 3 {opts}"));
    assert_eq!(result[0]["paired_imgsz"], 96);
    assert_eq!(result[0]["imgsz"], 64);
    let records = run_ok(&pred, &format!("--conf 0.001 {opts}"));
    let done = records.last().unwrap();
    assert_eq!(done["paired_imgsz"], 96);
    assert_eq!(done["images"], result[0]["images"]);
    assert_eq!(done["failed"], 0);
    assert!(done["boxes"].as_u64().unwrap() > 0);
    for r in &records[..records.len() - 1] {
        let boxes = r["boxes"].as_array().unwrap();
        assert!(boxes.len() <= 8);
        assert!(boxes.iter().all(|b| b["score"].as_f64().unwrap() > 0.001));
    }
    super::run_err(&val, "--paired-imgsz 79", 2, "invalid_config");
    super::run_err(&pred, "--paired-imgsz 8224", 2, "invalid_config");
    // A conflict with a parent flag alone can silence clap's requires check
    // for the parent's sub-options. None may silently change meaning here.
    for conflict in [
        "--tile 512",
        "--tile-overlap 0.2",
        "--no-tile-full-image",
        "--tile-batch 2",
        "--tile-merge iou",
        "--tta",
        "--tta-scales 1.0",
        "--no-tta-hflip",
    ] {
        super::run_err(&pred, &format!("--paired-imgsz 96 {conflict}"), 2, "usage");
    }
}

#[test]
fn pyramid_views_on_val_and_predict() {
    for cmd in ["val", "predict"] {
        let desc = super::run_last(&["describe", cmd], "");
        let args = desc["args"].as_array().unwrap();
        let refine = args.iter().find(|arg| arg["long"] == "--refine-pyramid").unwrap();
        assert_eq!(refine["requires"], serde_json::json!(["--pyramid-sizes"]));
        let adaptive = args.iter().find(|arg| arg["long"] == "--adaptive-pyramid").unwrap();
        assert_eq!(adaptive["requires"], serde_json::json!(["--pyramid-sizes"]));
        let pair = args.iter().find(|arg| arg["long"] == "--adaptive-pair").unwrap();
        assert_eq!(pair["requires"], serde_json::json!(["--pyramid-sizes"]));
    }
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    let images = data.join("images/val");
    let val = ["val", "--model", s(&best), "--data", s(data)];
    let pred = ["predict", "--model", s(&best), s(&images)];
    let opts = "--pyramid-sizes 64,96,128,64 --max-det 8 --fusion sebf --score dfl-rank";
    let result = run_ok(&val, &format!("--workers 1 --batch 3 {opts}"));
    let records = run_ok(&pred, &format!("--conf 0.001 {opts}"));
    let done = records.last().unwrap();
    assert_eq!(result[0]["imgsz"], 64);
    for record in [&result[0], done] {
        assert_eq!(record["pyramid_sizes"], serde_json::json!([64, 96, 128, 64]));
        assert!(record["paired_imgsz"].is_null());
        assert!(record.get("refine_pyramid").is_none());
    }
    assert_eq!(done["images"], result[0]["images"]);
    assert_eq!(done["failed"], 0);
    assert!(done["boxes"].as_u64().unwrap() > 0);
    for r in &records[..records.len() - 1] {
        let boxes = r["boxes"].as_array().unwrap();
        assert!(boxes.len() <= 8 && boxes.iter().all(|b| b["score"].as_f64().unwrap() > 0.001));
    }
    let refined = format!("{opts} --refine-pyramid");
    let scored = run_ok(&val, &format!("--workers 1 --batch 3 {refined}"));
    let images = run_ok(&pred, &format!("--conf 0.001 {refined}"));
    assert_eq!(scored[0]["refine_pyramid"], true);
    assert_eq!(images.last().unwrap()["refine_pyramid"], true);
    assert_eq!(images.last().unwrap()["failed"], 0);
    assert_eq!(images.len(), records.len());
    assert!(images.iter().zip(&records).any(|(a, b)| a["boxes"].is_array() && a["boxes"] != b["boxes"]));
    for a in [&val[..], &pred[..]] {
        super::run_err(a, "--refine-pyramid", 2, "usage");
        super::run_err(a, "--refine-pyramid --imgsz 64", 2, "usage");
    }
    super::run_err(&pred, "--refine-pyramid --tta-scales 1.0", 2, "usage");
    super::run_err(&val, "--pyramid-sizes 64,96,128", 2, "invalid_config");
    super::run_err(&pred, "--pyramid-sizes 64,96,128,8224", 2, "invalid_config");
    for conflict in ["--paired-imgsz 96", "--imgsz 64"] {
        super::run_err(&val, &format!("{opts} {conflict}"), 2, "usage");
    }
    for conflict in
        ["--imgsz 64", "--paired-imgsz 96", "--tile 32", "--tile-merge iou", "--tta", "--no-tta-hflip"]
    {
        super::run_err(&pred, &format!("{opts} {conflict}"), 2, "usage");
    }
}

#[test]
fn adaptive_pyramid_reports_fourth_passes_and_rejects_ambiguous_sizes() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    let images = data.join("images/val");
    let val = ["val", "--model", s(&best), "--data", s(data)];
    let pred = ["predict", "--model", s(&best), s(&images)];
    let opts = "--pyramid-sizes 32,64,64,96 --adaptive-pyramid --max-det 8 --conf 0.001";
    let v = run_ok(&val, &format!("--workers 1 --batch 3 {opts}"));
    let p = run_ok(&pred, opts);
    for record in [&v[0], p.last().unwrap()] {
        assert_eq!(record["adaptive_pyramid"], true);
        assert_eq!(record["refine_pyramid"], true);
        assert!(record["fourth_view_images"].as_u64().unwrap() <= record["images"].as_u64().unwrap());
    }
    for cmd in [&val[..], &pred[..]] {
        super::run_err(cmd, "--adaptive-pyramid", 2, "usage");
        super::run_err(cmd, "--adaptive-pyramid --pyramid-sizes 64,96,128,128", 2, "invalid_config");
        super::run_err(cmd, &format!("{opts} --paired-imgsz 96"), 2, "usage");
    }
    super::run_err(&pred, "--adaptive-pyramid --tile-overlap 0.2", 2, "usage");
}

#[test]
fn adaptive_pair_reports_one_choice_per_image_and_requires_ordered_sizes() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    let images = data.join("images/val");
    let val = ["val", "--model", s(&best), "--data", s(data)];
    let pred = ["predict", "--model", s(&best), s(&images)];
    let opts = "--pyramid-sizes 32,64,96,128 --adaptive-pair --max-det 8 --conf 0.001";
    let v = run_ok(&val, &format!("--workers 1 --batch 3 {opts}"));
    let p = run_ok(&pred, opts);
    for record in [&v[0], p.last().unwrap()] {
        assert_eq!(record["adaptive_pair"], true);
        assert_eq!(record["refine_pyramid"], true);
        let counts = record["second_view_images"].as_array().unwrap();
        assert_eq!(counts.len(), 3);
        assert_eq!(
            counts.iter().map(|n| n.as_u64().unwrap()).sum::<u64>(),
            record["images"].as_u64().unwrap()
        );
        assert!(record.get("fourth_view_images").is_none());
    }
    let mut total = [0u64; 3];
    for row in &p[..p.len() - 1] {
        let i = [64, 96, 128].iter().position(|&s| row["second_imgsz"] == s).unwrap();
        total[i] += 1;
    }
    assert_eq!(p.last().unwrap()["second_view_images"], serde_json::json!(total));
    for cmd in [&val[..], &pred[..]] {
        super::run_err(cmd, "--adaptive-pair", 2, "usage");
        super::run_err(cmd, "--adaptive-pair --pyramid-sizes 32,64,64,128", 2, "invalid_config");
        super::run_err(cmd, &format!("{opts} --adaptive-pyramid"), 2, "usage");
        super::run_err(cmd, &format!("{opts} --imgsz 64"), 2, "usage");
    }
    super::run_err(&pred, "--adaptive-pair --no-tta-hflip", 2, "usage");
}

#[test]
fn tta_hflip_on_val_and_predict_single_and_pyramid() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    let images = data.join("images/val");
    let val = ["val", "--model", s(&best), "--data", s(data)];
    let pred = ["predict", "--model", s(&best), s(&images)];

    // Single-scale --tta-hflip on val and predict.
    let v_single = run_ok(&val, "--workers 1 --batch 2 --imgsz 64 --max-det 8 --tta-hflip");
    assert_eq!(v_single[0]["tta_hflip"], true);
    let p_single = run_ok(&pred, "--conf 0.001 --imgsz 64 --max-det 8 --tta-hflip");
    assert_eq!(p_single.last().unwrap()["tta_hflip"], true);
    assert_eq!(p_single.last().unwrap()["failed"], 0);

    // 8-view pyramid (--pyramid-sizes ... --tta-hflip --refine-pyramid) on val and predict.
    let opts =
        "--pyramid-sizes 64,96,64,96 --tta-hflip --refine-pyramid --max-det 8 --fusion sebf --score dfl-rank";
    let v_pyr = run_ok(&val, &format!("--workers 1 --batch 2 {opts}"));
    let p_pyr = run_ok(&pred, &format!("--conf 0.001 {opts}"));
    for rec in [&v_pyr[0], p_pyr.last().unwrap()] {
        assert_eq!(rec["tta_hflip"], true);
        assert_eq!(rec["refine_pyramid"], true);
        assert_eq!(rec["pyramid_sizes"], serde_json::json!([64, 96, 64, 96]));
    }
    for conflict in ["--tta", "--no-tta-hflip", "--tile 64", "--budget-ms 10"] {
        super::run_err(&pred, &format!("--tta-hflip {conflict}"), 2, "usage");
    }
}
