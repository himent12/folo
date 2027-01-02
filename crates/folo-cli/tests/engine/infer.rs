//! Regression tests for `folo predict`, `folo val`, and `folo export`.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::common::{
    Cli, DirLink, assert_match, assert_omits, events_of, insert_meta_keys, read_json, varr, vf, vs, vu,
    write_synth_yolo,
};
use super::{first_file, tiny_run};

/// Shared fixture for `predict --save` symlink / overwrite safety tests.
pub(super) fn save_fixture(tag: &str) -> Cli {
    let t = Cli::new(tag).cpu();
    super::common::save_tiny_model(&t.join("model.folo"), &["box"], Some(32), 3);
    for (dir, color) in [("a", [255u8, 0, 0]), ("b", [0u8, 0, 255])] {
        let parent = t.join("in").join(dir);
        std::fs::create_dir_all(&parent).unwrap();
        image::RgbImage::from_pixel(32, 32, image::Rgb(color)).save(parent.join("same.png")).unwrap();
    }
    std::fs::create_dir(t.join("out")).unwrap();
    t
}

fn rd(p: impl AsRef<Path>) -> Vec<u8> {
    std::fs::read(p).unwrap()
}
fn rl(p: impl AsRef<Path>) -> PathBuf {
    std::fs::read_link(p).unwrap()
}
fn md(p: impl AsRef<Path>) {
    std::fs::create_dir_all(p).unwrap();
}
fn wr(p: impl AsRef<Path>, bytes: &[u8]) {
    std::fs::write(p, bytes).unwrap();
}
fn cp(src: impl AsRef<Path>, dst: impl AsRef<Path>) {
    std::fs::copy(src, dst).unwrap();
}

#[test]
fn predict_keeps_errors_in_order_skips_link_cycles_and_protects_unselected() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-predict-decode");
    let src = first_file(&tiny.images);
    cp(&src, t.join("a.png"));
    cp(&src, t.join("z.png"));
    wr(t.join("bad.jpg"), b"not an image");
    let (lines, human) = t.both(
        "predict --model {0} @z.png @a.png @bad.jpg @a.png @a.png @bad.jpg @bad.jpg \
         --vid-stride 2 --max-frames 3 --track --save @saved",
    );
    let [first, error, last, done] = lines.as_slice() else { panic!("{lines:?}") };
    for (p, file, i) in [(first, "z.png", 0), (last, "a.png", 1)] {
        assert_match(p, json!({"event": "prediction", "frame_index": i}));
        assert!(vs(&p["file"]).ends_with(file) && Path::new(vs(&p["saved"])).is_file());
    }
    assert_match(error, json!({"event": "error", "error": {"code": "image_decode_failed"}}));
    assert_match(
        done,
        json!({"event": "done", "images": 2, "failed": 1, "first_timing": first["timing"], "mean_timing": last["timing"]}),
    );
    assert!(human.contains("2 images, ") && !t.join("saved/bad.jpg").exists());

    let (code, fail_lines, _) = t.run("predict --model {0} @bad.jpg @bad.jpg");
    assert_eq!(
        (code, fail_lines[2]["images"].as_u64(), fail_lines[3]["error"]["code"].as_str()),
        (1, Some(0), Some("image_decode_failed"))
    );

    // Directory link cycles are skipped; unselected inputs behind save links are protected.
    md(t.join("input/run-3"));
    md(t.join("external"));
    for dst in ["input/a.png", "input/run-3/b.png", "external/c.png", "input/z.png"] {
        cp(&src, t.join(dst));
    }
    let _links = (
        DirLink::new(&t.join("input"), t.join("input/loop")),
        DirLink::new(&t.join("input/run-3"), t.join("input/latest")),
        DirLink::new(&t.join("external"), t.join("input/extra.jpg")),
    );
    let cyc = t.lines("predict --model {0} @input");
    let preds: Vec<&str> = events_of(&cyc, "prediction").into_iter().map(|l| vs(&l["file"])).collect();
    let expected = ["/a.png", "/extra.jpg/c.png", "/latest/b.png", "/run-3/b.png", "/z.png"];
    assert_eq!(preds.len(), expected.len());
    for (path, suffix) in preds.iter().zip(expected) {
        assert!(path.ends_with(suffix), "expected {suffix} in {preds:?}");
    }
    let sel_lines = t.lines("predict --model {0} @input --vid-stride 2 --max-frames 2 --save @out");
    let sel = events_of(&sel_lines, "prediction");
    assert_eq!(
        (sel.len(), sel[0]["file"].as_str(), sel[1]["file"].as_str()),
        (2, Some(preds[0]), Some(preds[2]))
    );

    md(t.join("prot/sub"));
    md(t.join("pout"));
    let _pl = DirLink::new(&t.join("prot/sub"), t.join("pout/sub"));
    wr(t.join("prot/sub/a.jpeg"), b"first");
    wr(t.join("prot/sub/a.jpg"), b"skipped");
    t.err_msg(2, "usage", "would overwrite", "predict --model {0} @prot --max-frames 1 --save @pout");
    assert_eq!(rd(t.join("prot/sub/a.jpg")), b"skipped");
}

#[test]
fn predict_save_symlink_and_overwrite_safety() {
    // 1. Linked parents reserve unique numbered names without overwriting inputs.
    let t = save_fixture("cli-save-safety").prefix("predict --model @model.folo");
    let shared = t.join("shared");
    md(&shared);
    let _links = (DirLink::new(&shared, t.join("out/a")), DirLink::new(&shared, t.join("out/b")));
    let before = ["a", "b"].map(|d| rd(t.join(format!("in/{d}/same.png"))));
    let p_lines = t.lines("@in --conf 0 --max-det 1 --save @out");
    let preds = events_of(&p_lines, "prediction");
    assert_eq!(preds.len(), 2);
    assert!(shared.join("same.png").is_file() && shared.join("same_2.png").is_file());
    assert_eq!([rd(t.join("in/a/same.png")), rd(t.join("in/b/same.png"))], before);

    // 2. Cannot replace an input directory link.
    let (real, dir_in) = (t.join("real"), t.join("in_anc/b/same.png"));
    md(t.join("in_anc/a"));
    md(t.join("in_anc/b"));
    cp(t.join("in/a/same.png"), t.join("in_anc/a/same.png"));
    md(&real);
    wr(real.join("child.png"), &before[1]);
    md(t.join("out3"));
    let _l3 = (DirLink::new(&real, dir_in.clone()), DirLink::new(&t.join("in_anc/b"), t.join("out3/a")));
    let link_before = rl(&dir_in);
    t.err_msg(2, "usage", "in_anc/b/same.png/child.png", "@in_anc --save @out3 --batch 2");
    assert_eq!(rl(&dir_in), link_before);

    // 3. Unix dangling feedback symlink cannot receive annotation.
    #[cfg(unix)]
    {
        md(t.join("fb_in/a"));
        md(t.join("fb_in/b"));
        cp(t.join("in/a/same.png"), t.join("fb_in/a/same.png"));
        let link = t.join("fb_in/b/same.png");
        std::os::unix::fs::symlink("../../fb_new/a/same.png", &link).unwrap();
        t.err_msg(2, "usage", "fb_in/b/same.png", "@fb_in --save @fb_new --batch 2");
        assert!(!t.join("fb_new").exists());
    }
}

#[test]
fn export_metadata_projected_onnx_and_clean_failure() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-export-meta");
    cp(&tiny.best, t.join("best.folo"));
    let amp = r#"{"scale":16384.0,"growth_factor":2.0,"backoff_factor":0.5,"growth_interval":2000,"growth_tracker":0,"skipped_steps":0,"skip_streak":0}"#;
    insert_meta_keys(
        &t.join("best.folo"),
        &[
            ("folo.custom", "keep-me"),
            ("folo.version", "0.0.1"),
            ("folo.amp", amp),
            ("folo.nonfinite_streak", "2"),
        ],
    );
    let sm = folo_nn::io::ModelFile::open(t.join("best.folo")).unwrap().metadata().clone();

    t.ok("export --model @best.folo --output @weights.folo --format weights");
    let m = folo_nn::io::ModelFile::open(t.join("weights.folo")).unwrap().metadata().clone();
    assert!(
        m.kind == folo_nn::io::FileKind::Weights
            && !m.fused
            && m.version.as_deref() == Some(env!("CARGO_PKG_VERSION"))
    );
    assert!(m.metrics == sm.metrics && m.extra.get("folo.custom").map(String::as_str) == Some("keep-me"));
    for k in ["folo.train", "folo.optim", "folo.sched", "folo.ema", "folo.rng", "folo.epoch", "folo.best"] {
        assert!(!m.extra.contains_key(k));
    }

    t.ok("export --model @best.folo --output @fused.folo --format folo");
    let mf = folo_nn::io::ModelFile::open(t.join("fused.folo")).unwrap().metadata().clone();
    assert!(
        !mf.extra.contains_key("folo.amp")
            && mf.extra.get("folo.nonfinite_streak").map(String::as_str) == Some("2")
    );

    // Projected ONNX preserves existing default output and strips AMP metadata.
    wr(t.join("best-decoded.onnx"), b"existing");
    let r = t.ok("export --model @best.folo --format onnx --project-neck --dynamic --decode");
    assert_match(&r, json!({"project_neck": true, "dynamic": true}));
    assert!(
        t.join("best-decoded-projected.onnx").is_file() && rd(t.join("best-decoded.onnx")) == b"existing"
    );
    let ob = rd(t.join("best-decoded-projected.onnx"));
    assert!(!ob.windows(8).any(|w| w == b"folo.amp") && ob.windows(11).any(|w| w == b"folo.custom"));

    // Failed exports leave no partial/temp output.
    md(t.join("out"));
    t.bad("export --model {0} --output @out/bad-o2o.onnx --format onnx --head o2o");
    for flags in ["", " --format onnx --decode"] {
        t.err_msg(
            2,
            "usage",
            "--max-det",
            &format!("export --model {{0}} --output @out/no{flags} --max-det 5"),
        );
    }
    let mut bytes = rd(&tiny.best);
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes.truncate(8 + hlen + 16);
    wr(t.join("corrupt.folo"), &bytes);
    t.err(1, "invalid_weights", "export --model @corrupt.folo --output @out/from-corrupt.folo");
    assert_eq!(std::fs::read_dir(t.join("out")).unwrap().count(), 0);
}

#[test]
fn infer_upfront_validation_fit_area_model_dir_and_bare_yaml() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-infer-val");
    for (cmd, spec, flag) in [
        ("predict", "predict --model none.folo a.jpg --conf 1.5", "--conf"),
        ("val", "val --model none.folo --data none --fit-area --imgsz 8224", "--imgsz"),
    ] {
        let e = t.err_msg(2, "invalid_config", flag, spec);
        assert!(vs(&e["hint"]).contains(&format!("folo describe {cmd} --json")));
    }
    t.err(3, "model_not_found", "val --model none.folo --data none --imgsz 8224");
    wr(t.join("existing.png"), b"x");
    t.err_msg(2, "usage", "--save", "predict --model none.folo a.jpg --save @existing.png");
    t.usage("export --model none.folo --format onnx --project-neck --half");
    let p = t.sub("predict --model none.folo a.jpg");
    p.bad_msgs(&[("--tile", "--tile 0"), ("tta scales", "--tta --tta-scales 0")]);
    p.usage("--tile 64 --tta");

    // `--fit-area` checks checkpoint default imgsz before creating output dir.
    cp(&tiny.best, t.join("large.folo"));
    insert_meta_keys(&t.join("large.folo"), &[("folo.imgsz", "8224")]);
    t.err_msg(
        2,
        "invalid_config",
        "--fit-area",
        "val --model @large.folo --data {1} --fit-area --save-thresholds @new-dir/thresholds.json",
    );
    assert!(!t.join("new-dir").exists());
    assert_eq!(
        t.ok("val --model @large.folo --data {1} --fit-area --imgsz 64 --workers 1")["fit_area"],
        true
    );

    // Bare `data.yaml` derives parent folder name.
    let ds = t.join("pebbles");
    write_synth_yolo(&ds, 4, 64, &["circle"], 7, 0.25);
    let done = Cli::at(&*t)
        .cpu()
        .cwd(&ds)
        .ok("train --project @runs --data data.yaml --imgsz 64 --batch 2 --epochs 1 --workers 1");
    assert!(done["event"] == "done" && t.join("runs/pebbles-n").is_dir());
}

#[test]
fn val_coco_subset_categories_and_fail_fast_validation() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-val-coco-failfast");
    let make_coco = |name: &str| {
        t.ok(&format!("dataset convert {{1}} @{name} --to coco"));
        t.join(name)
    };
    let edit_val = |dir: &Path, f: &mut dyn FnMut(&mut Value)| {
        let p = dir.join("annotations/instances_val.json");
        let mut doc: Value = read_json(&p);
        f(&mut doc);
        std::fs::write(&p, doc.to_string()).unwrap();
    };

    let (_coco, subset) = (make_coco("coco"), make_coco("coco_subset"));
    let mut square_id = 0;
    edit_val(&subset, &mut |doc| {
        square_id = vu(&varr(&doc["categories"]).iter().find(|c| c["name"] == "square").unwrap()["id"]);
        doc["categories"].as_array_mut().unwrap().retain(|c| c["id"].as_u64() == Some(square_id));
        doc["annotations"].as_array_mut().unwrap().retain(|a| a["category_id"].as_u64() == Some(square_id));
    });

    let r = t.ok("val --model {0} --data @coco_subset --save-json @subset_eval/dets.json --workers 1 --coco");
    let dets: Vec<Value> = read_json(&t.join("subset_eval/dets.json"));
    assert!(r["coco"].is_object() && dets.iter().all(|d| d["category_id"].as_u64() == Some(square_id)));

    cp(&tiny.best, t.join("swapped.folo"));
    insert_meta_keys(&t.join("swapped.folo"), &[("folo.classes", r#"["square","circle"]"#)]);
    let bad_undecl = make_coco("coco_undeclared_cat");
    edit_val(&bad_undecl, &mut |d| {
        let img_id = vu(&d["images"][0]["id"]);
        d["annotations"].as_array_mut().unwrap().push(json!({"id": 9999, "image_id": img_id, "category_id": 999, "bbox": [4, 4, 10, 10], "area": 100.0, "iscrowd": 0}));
    });
    for (tag, model, data, extra) in [
        ("swap", "@swapped.folo", "@coco_subset", "--coco"),
        ("undecl", "{0}", "@coco_undeclared_cat", "--coco"),
        ("split", "{0}", "@coco", "--split test"),
    ] {
        t.err(
            1,
            "invalid_dataset",
            &format!(
                "val --model {model} --data {data} --save-json @refused_{tag}/dets.json --workers 1 {extra}"
            ),
        );
        assert!(!t.join(format!("refused_{tag}")).exists(), "{tag}");
    }
}

#[test]
fn val_and_predict_propagate_iou_alpha_rank_and_edge_tables() {
    use folo_core::{Tensor, no_grad};
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
    use folo_vision::model::{FoloModel, ModelConfig};

    let tiny = tiny_run();
    let src_img = first_file(&tiny.images);
    let t = tiny.cli("cli-rank-edge-tables").with(&[&tiny.best, &tiny.data, &tiny.images, &src_img]);

    // 1. FoloV2 IoU head + iou_alpha + embedded 27-feature rank_table.
    let mut v2_cfg = FoloV2Config::new("n", 2).unwrap();
    v2_cfg.iou_head = true;
    let mut model = FoloV2Model::new(v2_cfg).unwrap();
    model.set_imgsz(64);
    {
        let _g = no_grad();
        for lv in &model.head.levels {
            if let Some(bias) = lv.box_branch.iou_out.as_ref().and_then(|o| o.bias.as_ref()) {
                bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    model.save(t.join("folo2-iou.folo")).unwrap();

    let (f2_v, f2_p) =
        (t.sub("val --model @folo2-iou.folo --data {1}"), t.sub("predict --model @folo2-iou.folo {2}"));
    let f2_base = f2_p.sub("--conf 0.0 --max-det 10");
    assert!(
        vf(&f2_base.lines("--iou-alpha 0.0 --batch 2")[0]["boxes"][0]["score"])
            < vf(&f2_base.lines("--iou-alpha 0.5 --batch 2")[0]["boxes"][0]["score"])
    );

    let mut linear27 = [0.0f32; 27];
    (linear27[25], linear27[26]) = (0.3, 0.2);
    let table27 = folo_vision::LoadedRankTable::Iou(Box::new(folo_vision::RankTable {
        center: [0.0; 27],
        gain: [1.0; 27],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: linear27,
        shift: 0.0,
        input: [[0.0; 12]; 27],
    }));
    std::fs::write(t.join("rank27.json"), table27.to_json_string().unwrap()).unwrap();
    f2_v.err_msg(
        2,
        "invalid_config",
        "--iou-alpha 0.0",
        "--score dfl-rank --rank-table @rank27.json --iou-alpha 0.5",
    );
    t.err_msg(
        2,
        "invalid_config",
        "iou_head",
        "val --model {0} --data {1} --score dfl-rank --rank-table @rank27.json --iou-alpha 0.0",
    );

    t.ok("weights tables @folo2-iou.folo -o @embedded.folo --rank-table @rank27.json");
    let (ev, ep) =
        (t.sub("val --model @embedded.folo --data {1}"), t.sub("predict --model @embedded.folo {2}"));
    assert_match(
        &ev.ok(""),
        json!({"rank_table":"embedded","rank_table_features":27,"score":"dfl-rank","fusion":"sebf","iou_alpha":0.0}),
    );
    let flags = "--score dfl-rank --iou 0.78 --iou-alpha 0 --conf 0 --max-det 10";
    assert_eq!(
        ep.lines(flags)[0]["boxes"],
        f2_p.lines(&format!("{flags} --rank-table @rank27.json"))[0]["boxes"]
    );
    insert_meta_keys(&t.join("embedded.folo"), &[("folo.rank_table", "invalid")]);
    ev.err_msg(2, "invalid_config", "folo.rank_table", "--score dfl-rank");
    assert_omits(&ep.ok("--score dfl-rank --no-embedded-tables"), &["rank_table", "rank_table_features"]);

    let v_rt = f2_v.ok("--score dfl-rank --rank-table @rank27.json --save-thresholds @rank27-thresholds.json --conf 0.001 --fusion sebf --iou-alpha 0.0 --refine-edges --edge-max-area-frac 0.25");
    assert_match(&v_rt, json!({"rank_table_features": 27, "refine_edges": true, "edge_max_area_frac": 0.25}));
    assert!(
        vs(&f2_p.ok(
            "--score dfl-rank --thresholds @rank27-thresholds.json --max-det 10 --fusion sebf --iou-alpha 0.0"
        )["thresholds"]["mismatch"])
        .contains("rank_table")
    );

    // 2. Runtime & embedded edge table end-to-end.
    let mut m_edge = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    m_edge.set_imgsz(64);
    {
        let _g = no_grad();
        for lv in &m_edge.head.levels {
            if let Some(bias) = &lv.cls_branch.out.bias {
                bias.copy_from(&Tensor::from_vec(vec![0.5f32, 0.25], [2]).unwrap()).unwrap();
            }
        }
    }
    m_edge.save(t.join("folo-n-edges.folo")).unwrap();

    let mut custom = folo_vision::LoadedEdgeTable::builtin();
    custom.out.iter_mut().for_each(|w| *w = -(*w) * 1.5);
    custom.offset += 1.25;
    std::fs::write(t.join("edges-custom.json"), custom.to_json_string().unwrap()).unwrap();

    let ep_e = t.sub("predict --model @folo-n-edges.folo --refine-edges {3} --max-det 10");
    let (p_def, p_cus) = (ep_e.lines("--conf 0.0"), ep_e.lines("--edge-table @edges-custom.json --conf 0.0"));
    assert_ne!(p_def[0]["boxes"], p_cus[0]["boxes"]);

    t.ok("weights tables @folo-n-edges.folo -o @embedded-edge.folo --edge-table @edges-custom.json");
    let emb = t.sub("predict --model @embedded-edge.folo {3} --conf 0 --max-det 10");
    let oob_edge = emb.lines("");
    assert_eq!(oob_edge[0]["boxes"], p_cus[0]["boxes"]);
    assert_match(oob_edge.last().unwrap(), json!({"refine_edges": true, "edge_table": "embedded"}));
    assert_eq!(emb.ok("--no-embedded-tables")["effective"]["refine_edges"], json!(false));
}
