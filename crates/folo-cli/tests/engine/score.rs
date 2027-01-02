//! Opt-in score rules and multi-view size policies through `val` and `predict`.

use serde_json::{Value, json};

use super::common::{Cli, assert_match, varr, vf, vu};
use super::tiny_run;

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
fn auto_size_canvas_and_flag_conflicts() {
    let t = Cli::new("cli-auto-size").cpu();
    t.usages(&[
        "val --model missing.folo --data unused --auto-size --imgsz 640",
        "val --model missing.folo --data unused --auto-size --rect",
        "predict --model missing.folo unused.jpg --auto-size --tile 512",
    ]);
    t.bad("val --model missing.folo --data unused --auto-size --batch 2");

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
    let want = json!({"auto_size": true, "effective": {"imgsz": 960, "rect": true}, "canvases": [{"width": w, "height": h, "images": 1}], "mean_input_pixels": (w * h) as f64});
    assert!(val["imgsz"].is_null());
    assert_match(out.last().unwrap(), want.clone());
    assert_match(&val, want);
}

#[test]
fn score_rules_and_refine_edges_on_val_and_predict() {
    let t = tiny_run().bare();

    // Consensus scoring monotonically reduces/preserves box scores with identical geometry.
    assert_eq!(t.ok("val --model {0} --data {1} --workers 1 --score consensus")["score"], "consensus");
    let boxes_of = |extra: &str| {
        let mut out: Vec<(String, f64)> = t
            .lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {extra}"))
            .iter()
            .filter(|l| l["event"] == "prediction")
            .flat_map(|p| {
                let file = p["file"].to_string();
                varr(&p["boxes"]).iter().map(move |b| {
                    (
                        format!("{file} {},{},{},{},{}", b["x1"], b["y1"], b["x2"], b["y2"], b["class"]),
                        vf(&b["score"]),
                    )
                })
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };
    let (plain, consensus) = (boxes_of(""), boxes_of("--score consensus"));
    assert!(!plain.is_empty() && plain.len() == consensus.len());
    assert!(
        plain.iter().zip(&consensus).all(|(p, c)| p.0 == c.0 && c.1 <= p.1)
            && plain.iter().zip(&consensus).any(|(p, c)| c.1 < p.1)
    );

    // dfl-loop and dfl-rank feedback rules.
    for rule in ["dfl-loop", "dfl-rank"] {
        let opts = format!("--fusion sebf --iou 0.78 --max-det 1000 --score {rule}");
        assert_eq!(t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 {opts}"))["score"], rule);
        let out = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {opts}"));
        assert!(
            out.iter()
                .filter(|l| l["event"] == "prediction")
                .flat_map(|p| varr(&p["boxes"]))
                .all(|b| (0.0..=1.0).contains(&vf(&b["score"])))
        );
    }

    // One-pass --refine-edges + --rect / --fit-area preserve classes & scores and reject multi-view conflicts.
    let args = "--imgsz 64 --max-det 8 --conf 0.001";
    let res = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 --refine-edges {args}"));
    assert!(res["refine_edges"] == true && res.get("rect").is_none());
    for (flag, key) in [("--rect", "rect"), ("--fit-area", "fit_area")] {
        assert_match(
            &t.ok(&format!("val --model {{0}} --data {{1}} --batch 1 {flag} --refine-edges {args}")),
            json!({ key: true, "refine_edges": true, "images": res["images"] }),
        );
    }
    t.usage("val --model {0} --data {1} --fit-area --rect");
    let base = t.lines(&format!("predict --model {{0}} {{2}} {args}"));
    let refined = t.lines(&format!("predict --model {{0}} {{2}} --refine-edges {args}"));
    assert_match(
        &t.ok(&format!("predict --model {{0}} {{2}} --fit-area --refine-edges {args}")),
        json!({"fit_area": true, "refine_edges": true}),
    );
    assert_eq!(base.len(), refined.len());
    for (a, b) in base[..base.len() - 1].iter().zip(&refined) {
        assert!(
            varr(&a["boxes"])
                .iter()
                .zip(varr(&b["boxes"]))
                .all(|(x, y)| (&x["score"], &x["class"]) == (&y["score"], &y["class"]))
        );
    }
    t.usages(&[
        "val --model {0} --data {1} --refine-edges --paired-imgsz 96",
        "predict --model {0} {2} --refine-edges --tta",
    ]);
}

#[test]
fn multi_view_paired_pyramid_adaptive_and_tta_hflip() {
    let t = tiny_run().bare();

    // Paired views.
    let p_opts = "--paired-imgsz 96 --imgsz 64 --max-det 8 --fusion sebf --score dfl-rank";
    let res = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {p_opts}"));
    let recs = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {p_opts}"));
    assert_match(&res, json!({"paired_imgsz": 96, "imgsz": 64}));
    assert_view_predictions(&res, &recs);
    t.bad("val --model {0} --data {1} --paired-imgsz 79");
    t.usage("predict --model {0} {2} --paired-imgsz 96 --tile 512");

    // Pyramid views + --refine-pyramid.
    let pyr = "--pyramid-sizes 64,96,128,64 --max-det 8 --fusion sebf --score dfl-rank";
    let pres = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {pyr}"));
    let precs = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {pyr}"));
    assert_eq!(pres["pyramid_sizes"], json!([64, 96, 128, 64]));
    assert_view_predictions(&pres, &precs);
    let scored =
        t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {pyr} --refine-pyramid"));
    let images = t.lines(&format!("predict --model {{0}} {{2}} --conf 0.001 {pyr} --refine-pyramid"));
    assert_eq!(
        (scored["refine_pyramid"].as_bool(), images.last().unwrap()["refine_pyramid"].as_bool()),
        (Some(true), Some(true))
    );
    assert!(images.iter().zip(&precs).any(|(a, b)| a["boxes"].is_array() && a["boxes"] != b["boxes"]));
    t.usage("val --model {0} --data {1} --refine-pyramid");
    t.bad("val --model {0} --data {1} --pyramid-sizes 64,96,128");

    // Adaptive pyramid + adaptive pair.
    let ap_opts = "--pyramid-sizes 32,64,64,96 --adaptive-pyramid --max-det 8 --conf 0.001";
    let av = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {ap_opts}"));
    let ap = t.lines(&format!("predict --model {{0}} {{2}} {ap_opts}"));
    for rec in [&av, ap.last().unwrap()] {
        assert_match(rec, json!({"adaptive_pyramid": true, "refine_pyramid": true}));
        assert!(vu(&rec["fourth_view_images"]) <= vu(&rec["images"]));
    }
    t.err(2, "invalid_config", "val --model {0} --data {1} --adaptive-pyramid --pyramid-sizes 64,96,128,128");

    let pair_opts = "--pyramid-sizes 32,64,96,128 --adaptive-pair --max-det 8 --conf 0.001";
    let pv = t.ok(&format!("val --model {{0}} --data {{1}} --workers 1 --batch 3 {pair_opts}"));
    let pp = t.lines(&format!("predict --model {{0}} {{2}} {pair_opts}"));
    for rec in [&pv, pp.last().unwrap()] {
        assert_match(rec, json!({"adaptive_pair": true, "refine_pyramid": true}));
        assert_eq!(varr(&rec["second_view_images"]).iter().map(vu).sum::<u64>(), vu(&rec["images"]));
    }
    t.err(2, "invalid_config", "val --model {0} --data {1} --adaptive-pair --pyramid-sizes 32,64,64,128");

    // --tta-hflip single & pyramid.
    assert_match(
        &t.ok("predict --model {0} {2} --conf 0.001 --imgsz 64 --max-det 8 --tta-hflip"),
        json!({"tta_hflip": true, "failed": 0}),
    );
    assert_match(
        &t.ok("val --model {0} --data {1} --workers 1 --batch 2 --pyramid-sizes 64,96,64,96 --tta-hflip --refine-pyramid --max-det 8 --fusion sebf --score dfl-rank"),
        json!({"tta_hflip": true, "refine_pyramid": true, "pyramid_sizes": [64, 96, 64, 96]}),
    );
    t.usage("predict --model {0} {2} --tta-hflip --tta");
}
