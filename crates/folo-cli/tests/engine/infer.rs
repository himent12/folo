//! Regression tests for `folo predict`, `folo val`, and `folo export`.

use std::path::Path;

use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{
    DirLink, assert_match, edit_folo_meta, folo_cmd, run_cmd_json, s, varr, vs, write_synth_yolo,
};
use super::{first_file, run_err, run_ok, tiny_run};

fn insert_meta_keys(path: &Path, pairs: &[(&str, &str)]) {
    edit_folo_meta(path, |meta| {
        for &(k, v) in pairs {
            meta.insert(k.into(), Value::String(v.into()));
        }
    });
}

#[test]
fn predict_skips_directory_link_cycles() {
    let tiny = tiny_run();
    let (best, src_img) = (tiny.run.join("weights/best.folo"), first_file(&tiny.data.join("images/val")));
    let root = TestDir::new("cli-predict-cycle");
    let (input, external, run3) = (root.join("input"), root.join("external"), root.join("input/run-3"));
    std::fs::create_dir_all(&run3).unwrap();
    std::fs::create_dir_all(&external).unwrap();
    for dst in [input.join("a.png"), run3.join("b.png"), external.join("c.png")] {
        std::fs::copy(&src_img, dst).unwrap();
    }

    let _self_loop = DirLink::new(&input, input.join("loop"));
    let _sibling_link = DirLink::new(&run3, input.join("latest"));
    let _ext_link = DirLink::new(&external, input.join("extra"));

    let lines = run_ok(&["predict", "--model", s(&best), s(&input)], "");
    let preds: Vec<&str> =
        lines.iter().filter(|l| l["event"] == "prediction").map(|l| vs(&l["file"])).collect();
    assert_eq!(preds.len(), 4, "{preds:?}");
    for suffix in ["/a.png", "/extra/c.png", "/latest/b.png", "/run-3/b.png"] {
        assert!(preds.iter().any(|p| p.ends_with(suffix)), "missing {suffix}");
    }
    assert_match(lines.last().unwrap(), json!({"event": "done", "images": 4}));
}

#[test]
fn export_weights_preserves_metadata() {
    let tiny = tiny_run();
    let root = TestDir::new("cli-export-weights-meta");
    let (src, out) = (root.join("best.folo"), root.join("weights.folo"));
    std::fs::copy(tiny.run.join("weights/best.folo"), &src).unwrap();
    insert_meta_keys(&src, &[("folo.custom", "keep-me"), ("folo.version", "0.0.1")]);
    let sm = folo_nn::io::ModelFile::open(&src).unwrap().metadata().clone();
    assert!(sm.metrics.is_some() && sm.created.is_some() && sm.version.as_deref() == Some("0.0.1"));

    run_ok(&["export", "--model", s(&src), "--output", s(&out)], "--format weights");
    let m = folo_nn::io::ModelFile::open(&out).unwrap().metadata().clone();
    assert_eq!(m.kind, folo_nn::io::FileKind::Weights);
    assert_eq!((m.fused, m.version.as_deref()), (false, Some(env!("CARGO_PKG_VERSION"))));
    assert_eq!((m.metrics, m.created), (sm.metrics, sm.created));
    assert_eq!(m.extra.get("folo.custom").map(String::as_str), Some("keep-me"));
    for k in ["folo.train", "folo.optim", "folo.sched", "folo.ema", "folo.rng", "folo.epoch", "folo.best"] {
        assert!(!m.extra.contains_key(k), "checkpoint key `{k}` must be dropped");
    }
}

#[test]
fn export_strips_amp_and_keeps_nonfinite_streak() {
    let tiny = tiny_run();
    let root = TestDir::new("cli-strip-amp");
    let (src, fused, onnx) = (root.join("best.folo"), root.join("a-fused.folo"), root.join("a.onnx"));
    std::fs::copy(tiny.run.join("weights/best.folo"), &src).unwrap();
    let amp = r#"{"scale":16384.0,"growth_factor":2.0,"backoff_factor":0.5,"growth_interval":2000,"growth_tracker":0,"skipped_steps":0,"skip_streak":0}"#;
    insert_meta_keys(&src, &[("folo.amp", amp), ("folo.nonfinite_streak", "2"), ("folo.custom", "keep-me")]);

    run_ok(&["export", "--model", s(&src), "--output", s(&fused)], "--format folo");
    let m = folo_nn::io::ModelFile::open(&fused).unwrap().metadata().clone();
    assert!(!m.extra.contains_key("folo.amp"));
    assert_eq!(m.extra.get("folo.nonfinite_streak").map(String::as_str), Some("2"));
    assert_eq!(m.extra.get("folo.custom").map(String::as_str), Some("keep-me"));

    run_ok(&["export", "--model", s(&src), "--output", s(&onnx)], "--format onnx");
    let bytes = std::fs::read(&onnx).unwrap();
    let has = |n: &[u8]| bytes.windows(n.len()).any(|w| w == n);
    assert!(!has(b"folo.amp") && has(b"folo.nonfinite_streak") && has(b"folo.custom"));
}

#[test]
fn predict_val_and_export_reject_invalid_args_before_opening_model() {
    let p_base = ["predict", "--model", "none.folo", "a.jpg"];
    for (flags, flag) in [
        ("--conf=-0.1", "--conf"),
        ("--conf 1.5", "--conf"),
        ("--conf NaN", "--conf"),
        ("--iou=-0.1", "--iou"),
        ("--iou 1.5", "--iou"),
        ("--iou NaN", "--iou"),
        ("--max-det 0", "--max-det"),
        ("--imgsz 33", "--imgsz"),
        ("--imgsz 0", "--imgsz"),
        ("--imgsz 8224", "--imgsz"),
    ] {
        let e = run_err(&p_base, flags, 2, "invalid_config");
        assert!(vs(&e["message"]).contains(flag) && vs(&e["hint"]).contains("folo describe predict --json"));
    }

    let v_base = ["val", "--model", "none.folo", "--data", "none"];
    for (flags, flag) in [
        ("--conf=-0.1", "--conf"),
        ("--conf 2", "--conf"),
        ("--iou 1.5", "--iou"),
        ("--max-det 0", "--max-det"),
        ("--batch 0", "--batch"),
        ("--imgsz 33", "--imgsz"),
        ("--fit-area --imgsz 8224", "--imgsz"),
    ] {
        let e = run_err(&v_base, flags, 2, "invalid_config");
        assert!(vs(&e["message"]).contains(flag) && vs(&e["hint"]).contains("folo describe val --json"));
    }
    run_err(&v_base, "--imgsz 8224", 3, "model_not_found");

    let root = TestDir::new("cli-predict-save-file");
    let file = root.join("existing.png");
    std::fs::write(&file, b"x").unwrap();
    for save in [s(&file), ""] {
        let e = run_err(&[&p_base[..], &["--save", save]].concat(), "", 2, "usage");
        assert!(vs(&e["message"]).contains("--save"));
    }

    let e_base = ["export", "--model", "none.folo", "--format", "onnx"];
    run_err(&e_base, "--project-neck --half", 2, "usage");
    run_err(&e_base[..3], "--format folo --project-neck", 2, "usage");
    for (flags, flag) in [("--max-det 0", "--max-det"), ("--batch 0", "--batch"), ("--imgsz 33", "--imgsz")] {
        assert!(vs(&run_err(&e_base, flags, 2, "usage")["message"]).contains(flag));
    }
}

#[test]
fn fit_area_checks_the_model_default_before_creating_outputs() {
    let tiny = tiny_run();
    let root = TestDir::new("cli-fit-area-default");
    let model = root.join("large.folo");
    std::fs::copy(tiny.run.join("weights/best.folo"), &model).unwrap();
    insert_meta_keys(&model, &[("folo.imgsz", "8224")]);
    let output = root.join("new-dir/thresholds.json");
    let val = ["val", "--model", s(&model), "--data", s(&tiny.data), "--fit-area"];
    let args = [&val[..], &["--save-thresholds", s(&output)]].concat();
    let err = run_err(&args, "", 2, "invalid_config");
    assert!(vs(&err["message"]).contains("--fit-area"));
    assert!(!root.join("new-dir").exists());
    assert_eq!(run_ok(&val, "--imgsz 64 --workers 1")[0]["fit_area"], true);
}

#[test]
fn projected_onnx_preserves_the_standard_default_output() {
    let root = TestDir::new("cli-export-projected");
    let src = root.join("model.folo");
    std::fs::copy(tiny_run().run.join("weights/best.folo"), &src).unwrap();
    let plain = root.join("model-decoded.onnx");
    std::fs::write(&plain, b"existing").unwrap();
    let rows = run_ok(&["export", "--model", s(&src)], "--format onnx --project-neck --dynamic --decode");
    let result = rows.last().unwrap();
    assert_eq!(result["project_neck"], true);
    assert_eq!(result["dynamic"], true);
    assert!(root.join("model-decoded-projected.onnx").is_file());
    assert_eq!(std::fs::read(plain).unwrap(), b"existing");
}

#[test]
fn model_directory_reports_directory_not_missing() {
    let root = TestDir::new("cli-model-is-dir");
    let dir = root.join("weights_folder");
    std::fs::create_dir_all(&dir).unwrap();
    let ds = s(&dir);
    for args in [
        &["predict", "--model", ds, "a.jpg"][..],
        &["val", "--model", ds, "--data", "none"],
        &["export", "--model", ds],
    ] {
        let e = run_err(args, "", 2, "usage");
        assert!(vs(&e["message"]).contains("directory") && !vs(&e["message"]).contains("does not exist"));
    }
}

#[test]
fn train_with_bare_data_yaml_derives_parent_folder_name() {
    let root = TestDir::new("cli-bare-yaml-train");
    let (ds, project) = (root.join("pebbles"), root.join("runs"));
    write_synth_yolo(&ds, 4, 64, &["circle"], 7, 0.25);
    let fl = "--json --data data.yaml --imgsz 64 --batch 2 --epochs 1 --workers 1 --device cpu";
    let args = super::common::argv(&["train", "--project", s(&project)], fl);
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(&args).current_dir(&ds));
    let done = lines.last().unwrap();
    assert!(code == 0 && done["event"] == "done" && project.join("pebbles-n").is_dir(), "{stderr}\n{done}");
    assert!(done["run_dir"].as_str().is_some_and(|p| p.ends_with("/pebbles-n")));
}

#[test]
fn failed_export_leaves_no_partial_output_or_temp_files() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let root = TestDir::new("cli-export-clean-fail");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let onnx_out = out_dir.join("bad-o2o.onnx");
    run_err(
        &["export", "--model", s(&best), "--output", s(&onnx_out)],
        "--format onnx --head o2o",
        2,
        "invalid_config",
    );
    assert!(!onnx_out.exists() && std::fs::read_dir(&out_dir).unwrap().count() == 0);

    let corrupt = root.join("corrupt.folo");
    let mut bytes = std::fs::read(&best).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes.truncate(8 + header_len + 16);
    std::fs::write(&corrupt, &bytes).unwrap();
    let folo_out = out_dir.join("from-corrupt.folo");
    run_err(&["export", "--model", s(&corrupt), "--output", s(&folo_out)], "", 1, "invalid_weights");
    assert!(!folo_out.exists() && std::fs::read_dir(&out_dir).unwrap().count() == 0);
}

#[test]
fn val_coco_subset_categories_and_fail_fast_validation() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let root = TestDir::new("cli-val-coco-failfast");
    let make_coco = |name: &str| {
        let p = root.join(name);
        run_ok(&["dataset", "convert", s(&tiny.data), s(&p)], "--to coco");
        p
    };
    let edit_val = |dir: &Path, f: &mut dyn FnMut(&mut Value)| {
        let p = dir.join("annotations/instances_val.json");
        let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        f(&mut doc);
        std::fs::write(&p, doc.to_string()).unwrap();
    };

    let (coco, subset) = (make_coco("coco"), make_coco("coco_subset"));
    let mut square_id = 0;
    edit_val(&subset, &mut |doc| {
        square_id =
            varr(&doc["categories"]).iter().find(|c| c["name"] == "square").unwrap()["id"].as_u64().unwrap();
        doc["categories"].as_array_mut().unwrap().retain(|c| c["id"].as_u64() == Some(square_id));
        doc["annotations"].as_array_mut().unwrap().retain(|a| a["category_id"].as_u64() == Some(square_id));
    });

    let dets_out = root.join("subset_eval/dets.json");
    let r = run_ok(
        &["val", "--model", s(&best), "--data", s(&subset), "--save-json", s(&dets_out)],
        "--workers 1 --coco",
    );
    assert!(r[0]["coco"].is_object());
    let written: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&dets_out).unwrap()).unwrap();
    assert!(written.iter().all(|d| d["category_id"].as_u64() == Some(square_id)));

    let swapped = root.join("swapped.folo");
    std::fs::copy(&best, &swapped).unwrap();
    insert_meta_keys(&swapped, &[("folo.classes", r#"["square","circle"]"#)]);

    let bad_empty = make_coco("coco_empty_cats");
    edit_val(&bad_empty, &mut |d| {
        d["categories"] = json!([]);
        d["annotations"] = json!([]);
    });

    let bad_undecl = make_coco("coco_undeclared_cat");
    edit_val(&bad_undecl, &mut |d| {
        d["categories"].as_array_mut().unwrap().retain(|c| c["id"].as_u64() == Some(square_id));
        let img_id = d["images"][0]["id"].as_u64().unwrap();
        let a = json!({"id": 9999, "image_id": img_id, "category_id": 999, "bbox": [4, 4, 10, 10], "area": 100.0, "iscrowd": 0});
        d["annotations"].as_array_mut().unwrap().push(a);
    });

    let bad_conflict = make_coco("coco_cat_conflict");
    let train_p = bad_conflict.join("annotations/instances_train.json");
    std::fs::write(&train_p, std::fs::read_to_string(&train_p).unwrap().replace("\"circle\"", "\"ring\""))
        .unwrap();

    for (tag, model, data, flags) in [
        ("swap", &swapped, &subset, "--workers 1 --coco"),
        ("empty", &best, &bad_empty, "--workers 1 --coco"),
        ("undecl", &best, &bad_undecl, "--workers 1 --coco"),
        ("conflict", &best, &bad_conflict, "--workers 1 --coco"),
        ("split", &best, &coco, "--workers 1 --split test"),
    ] {
        let out = root.join(format!("refused_{tag}/dets.json"));
        run_err(
            &["val", "--model", s(model), "--data", s(data), "--save-json", s(&out)],
            flags,
            1,
            "invalid_dataset",
        );
        assert!(!out.parent().unwrap().exists(), "{tag}");
    }
}

#[test]
fn predict_sahi_tile_and_tta_validation_and_execution() {
    let p_base = ["predict", "--model", "none.folo", "a.jpg"];
    for (flags, needle) in [
        ("--tile 0", "--tile"),
        ("--tile 64 --tile-overlap 1.0", "--tile-overlap"),
        ("--tile 64 --tile-overlap=-0.1", "--tile-overlap"),
        ("--tile 64 --tile-batch 0", "--tile-batch"),
        ("--tta --tta-scales 0", "tta scales"),
        ("--imgsz 64 --tta --tta-scales 200", "8192"),
    ] {
        assert!(vs(&run_err(&p_base, flags, 2, "invalid_config")["message"]).contains(needle), "{flags}");
    }
    for flags in ["--tile 64 --tta", "--tile-overlap 0.2", "--tta-scales 1.0", "--no-tta-hflip"] {
        run_err(&p_base, flags, 2, "usage");
    }

    let tiny = tiny_run();
    let (best, src_img) = (tiny.run.join("weights/best.folo"), first_file(&tiny.data.join("images/val")));
    let fl = "--device cpu --conf 0.001 --tile 32 --tile-overlap 0.25 --tile-batch 2 --tile-merge iou --no-tile-full-image";
    let l1 = run_ok(&["predict", "--model", s(&best), s(&src_img)], fl);
    assert_eq!((&l1[0]["event"], &l1.last().unwrap()["event"]), (&json!("prediction"), &json!("done")));
    // `--tta-scales` placed BEFORE positional `SOURCES` must not consume the image path.
    let a = [
        "predict",
        "--device",
        "cpu",
        "--model",
        s(&best),
        "--conf",
        "0.001",
        "--tta",
        "--tta-scales",
        "1.0,1.5",
        "--no-tta-hflip",
        s(&src_img),
    ];
    let l2 = run_ok(&a, "");
    assert_eq!((&l2[0]["event"], &l2.last().unwrap()["event"]), (&json!("prediction"), &json!("done")));
}

#[test]
fn val_and_predict_propagate_iou_alpha_iou_rank_blend_and_batch() {
    use folo_core::{Tensor, no_grad};
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

    let tiny = tiny_run();
    let dir = TestDir::new("cli-iou-alpha-batch");
    let mut v2_cfg = FoloV2Config::new("n", 2).unwrap();
    v2_cfg.iou_head = true;
    let mut model = FoloV2Model::new(v2_cfg).unwrap();
    model.set_imgsz(64);
    {
        let _g = no_grad();
        for lv in &model.head.levels {
            if let Some(iou_out) = &lv.box_branch.iou_out
                && let Some(bias) = &iou_out.bias
            {
                bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    let weights = dir.join("folo2-iou.folo");
    model.save(&weights).unwrap();

    // 1. `folo val` propagates `--iou-alpha` and `--iou-rank-blend`.
    let v0 = run_ok(
        &["val", "--device", "cpu", "--model", s(&weights), "--data", s(&tiny.data)],
        "--conf 0.001 --fusion sebf --score dfl-rank --iou-alpha 0.0 --iou-rank-blend 0.25",
    );
    assert_eq!(v0[0]["iou_alpha"], json!(0.0));
    assert_eq!(v0[0]["iou_rank_blend"], json!(0.25));

    // 2. `folo predict` propagates `--iou-alpha` and `--batch` (batch 2 matches batch 1 in order & boxes).
    let src_dir = tiny.data.join("images/val");
    let p_a0_b1 = run_ok(
        &["predict", "--device", "cpu", "--model", s(&weights), s(&src_dir)],
        "--conf 0.0 --max-det 10 --iou-alpha 0.0 --batch 1",
    );
    let p_a0_b2 = run_ok(
        &["predict", "--device", "cpu", "--model", s(&weights), s(&src_dir)],
        "--conf 0.0 --max-det 10 --iou-alpha 0.0 --batch 2",
    );
    let p_a5_b2 = run_ok(
        &["predict", "--device", "cpu", "--model", s(&weights), s(&src_dir)],
        "--conf 0.0 --max-det 10 --iou-alpha 0.5 --batch 2",
    );
    assert_eq!(p_a0_b1.len(), p_a0_b2.len());
    assert_eq!(p_a0_b2.last().unwrap()["batch"], json!(2));
    assert_eq!(p_a0_b2.last().unwrap()["iou_alpha"], json!(0.0));
    assert_eq!(p_a5_b2.last().unwrap()["iou_alpha"], json!(0.5));
    for (r1, r2) in p_a0_b1[..p_a0_b1.len() - 1].iter().zip(&p_a0_b2[..p_a0_b2.len() - 1]) {
        assert_eq!(r1["file"], r2["file"]);
        assert_eq!(r1["boxes"], r2["boxes"]);
    }
    let s0 = p_a0_b2[0]["boxes"][0]["score"].as_f64().unwrap();
    let s5 = p_a5_b2[0]["boxes"][0]["score"].as_f64().unwrap();
    assert!(s0 < s5, "expected positive iou bias to raise score at alpha=0.5: a0={s0} a0.5={s5}");

    // 3. Runtime 27-feature IoU `--rank-table` and `--edge-max-area-frac` wire end-to-end on `val` and `predict`.
    let mut linear27 = [0.0f32; 27];
    linear27[25] = 0.3;
    linear27[26] = 0.2;
    let table27 = folo_vision::LoadedRankTable::Iou(Box::new(folo_vision::RankTable {
        center: [0.0; 27],
        gain: [1.0; 27],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: linear27,
        shift: 0.0,
        input: [[0.0; 12]; 27],
    }));
    let table27_path = dir.join("rank27.json");
    std::fs::write(&table27_path, table27.to_json_string().unwrap()).unwrap();

    // 27-feature table rejects `--iou-alpha > 0` before model load and rejects a non-`iou_head` model.
    let bad_alpha = run_err(
        &[
            "val",
            "--device",
            "cpu",
            "--model",
            s(&weights),
            "--data",
            s(&tiny.data),
            "--score",
            "dfl-rank",
            "--rank-table",
            s(&table27_path),
            "--iou-alpha",
            "0.5",
        ],
        "",
        2,
        "invalid_config",
    );
    assert!(vs(&bad_alpha["message"]).contains("--iou-alpha 0.0"));

    let best = tiny.run.join("weights/best.folo");
    let bad_no_iou = run_err(
        &[
            "val",
            "--device",
            "cpu",
            "--model",
            s(&best),
            "--data",
            s(&tiny.data),
            "--score",
            "dfl-rank",
            "--rank-table",
            s(&table27_path),
            "--iou-alpha",
            "0.0",
        ],
        "",
        2,
        "invalid_config",
    );
    assert!(vs(&bad_no_iou["message"]).contains("iou_head"));

    // Valid `folo val` and `folo predict` with 27-feature `--rank-table` and `--refine-edges --edge-max-area-frac`.
    let saved_th = dir.join("rank27-thresholds.json");
    let v_rt = run_ok(
        &[
            "val",
            "--device",
            "cpu",
            "--model",
            s(&weights),
            "--data",
            s(&tiny.data),
            "--score",
            "dfl-rank",
            "--rank-table",
            s(&table27_path),
            "--save-thresholds",
            s(&saved_th),
        ],
        "--conf 0.001 --fusion sebf --iou-alpha 0.0 --refine-edges --edge-max-area-frac 0.25",
    );
    assert_eq!(v_rt[0]["rank_table_features"], json!(27));
    assert!(v_rt[0]["rank_table"].is_string());
    assert_eq!(v_rt[0]["refine_edges"], json!(true));
    assert_eq!(v_rt[0]["edge_max_area_frac"], json!(0.25));

    // Saved thresholds record the custom rank-table fingerprint, match cleanly when reused, and warn on mismatch.
    let th_doc: Value = serde_json::from_slice(&std::fs::read(&saved_th).unwrap()).unwrap();
    assert_eq!(th_doc["calibration_settings"]["rank_table"], json!(table27.fingerprint()));

    let p_rt = run_ok(
        &[
            "predict",
            "--device",
            "cpu",
            "--model",
            s(&weights),
            "--score",
            "dfl-rank",
            "--rank-table",
            s(&table27_path),
            "--thresholds",
            s(&saved_th),
            s(&src_dir),
        ],
        "--max-det 10 --fusion sebf --iou-alpha 0.0 --refine-edges --edge-max-area-frac 0.25",
    );
    let done = p_rt.last().unwrap();
    assert_eq!(done["rank_table_features"], json!(27));
    assert!(done["rank_table"].is_string());
    assert_eq!(done["refine_edges"], json!(true));
    assert_eq!(done["edge_max_area_frac"], json!(0.25));
    assert!(done["thresholds"].get("mismatch").is_none(), "same table should not warn: {done}");

    let p_mismatch = run_ok(
        &[
            "predict",
            "--device",
            "cpu",
            "--model",
            s(&weights),
            "--score",
            "dfl-rank",
            "--thresholds",
            s(&saved_th),
            s(&src_dir),
        ],
        "--max-det 10 --fusion sebf --iou-alpha 0.0",
    );
    let mismatch_msg = vs(&p_mismatch.last().unwrap()["thresholds"]["mismatch"]);
    assert!(mismatch_msg.contains("rank_table"), "{mismatch_msg}");
}

#[test]
fn val_and_predict_runtime_edge_table_end_to_end() {
    use folo_core::{Tensor, no_grad};
    use folo_vision::model::{FoloModel, ModelConfig};

    let tiny = tiny_run();
    let src_img = first_file(&tiny.data.join("images/val"));
    let dir = TestDir::new("cli-runtime-edge-table");

    // Raise class head biases so detections score well above `edges::FLOOR` (0.02) and actually
    // exercise RGB Box-Edges coordinate refinement end to end.
    let mut model = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    model.set_imgsz(64);
    {
        let _g = no_grad();
        for lv in &model.head.levels {
            if let Some(bias) = &lv.cls_branch.out.bias {
                bias.copy_from(&Tensor::from_vec(vec![0.5f32, 0.25], [2]).unwrap()).unwrap();
            }
        }
    }
    let best = dir.join("folo-n-edges.folo");
    model.save(&best).unwrap();

    let builtin = folo_vision::LoadedEdgeTable::builtin();
    let builtin_path = dir.join("edges-builtin.json");
    std::fs::write(&builtin_path, builtin.to_json_string().unwrap()).unwrap();

    let mut custom = folo_vision::LoadedEdgeTable::builtin();
    for w in &mut custom.out {
        *w = -(*w) * 1.5;
    }
    custom.offset += 1.25;
    let custom_path = dir.join("edges-custom.json");
    std::fs::write(&custom_path, custom.to_json_string().unwrap()).unwrap();

    // 1. `folo val` with `--refine-edges --edge-table` records path, fingerprint, and threshold calibration metadata.
    let saved_th = dir.join("edge-thresholds.json");
    let v_custom = run_ok(
        &[
            "val",
            "--device",
            "cpu",
            "--model",
            s(&best),
            "--data",
            s(&tiny.data),
            "--refine-edges",
            "--edge-table",
            s(&custom_path),
            "--save-thresholds",
            s(&saved_th),
        ],
        "--conf 0.001 --workers 1",
    );
    assert_eq!(v_custom[0]["refine_edges"], json!(true));
    assert!(v_custom[0]["edge_table"].is_string());
    assert_eq!(v_custom[0]["edge_table_fingerprint"], json!(custom.fingerprint()));
    let th_doc: Value = serde_json::from_slice(&std::fs::read(&saved_th).unwrap()).unwrap();
    assert_eq!(th_doc["calibration_settings"]["edge_table"], json!(custom.fingerprint()));

    // Omitting `--edge-table` omits the `edge_table` / `edge_table_fingerprint` fields.
    let v_plain = run_ok(
        &["val", "--device", "cpu", "--model", s(&best), "--data", s(&tiny.data), "--refine-edges"],
        "--conf 0.001 --workers 1",
    );
    assert!(v_plain[0].get("edge_table").is_none());
    assert!(v_plain[0].get("edge_table_fingerprint").is_none());

    // 2. `folo predict` with built-in JSON table matches omitted `--edge-table` bit-for-bit;
    //    custom table shifts box coordinates while preserving classes & scores.
    let p_default = run_ok(
        &["predict", "--device", "cpu", "--model", s(&best), "--refine-edges", s(&src_img)],
        "--conf 0.0 --max-det 10",
    );
    assert!(p_default.last().unwrap().get("edge_table").is_none());
    assert!(p_default.last().unwrap().get("edge_table_fingerprint").is_none());

    let p_builtin = run_ok(
        &[
            "predict",
            "--device",
            "cpu",
            "--model",
            s(&best),
            "--refine-edges",
            "--edge-table",
            s(&builtin_path),
            s(&src_img),
        ],
        "--conf 0.0 --max-det 10",
    );
    assert_eq!(p_builtin[0]["boxes"], p_default[0]["boxes"]);
    assert_eq!(p_builtin.last().unwrap()["edge_table_fingerprint"], json!(builtin.fingerprint()));

    let p_custom = run_ok(
        &[
            "predict",
            "--device",
            "cpu",
            "--model",
            s(&best),
            "--refine-edges",
            "--edge-table",
            s(&custom_path),
            "--thresholds",
            s(&saved_th),
            s(&src_img),
        ],
        "--max-det 10",
    );
    let done_custom = p_custom.last().unwrap();
    assert!(done_custom["edge_table"].is_string());
    assert_eq!(done_custom["edge_table_fingerprint"], json!(custom.fingerprint()));
    assert!(
        done_custom["thresholds"].get("mismatch").is_none(),
        "same edge table should not warn: {done_custom}"
    );

    let p_custom_all = run_ok(
        &[
            "predict",
            "--device",
            "cpu",
            "--model",
            s(&best),
            "--refine-edges",
            "--edge-table",
            s(&custom_path),
            s(&src_img),
        ],
        "--conf 0.0 --max-det 10",
    );
    let def_boxes = varr(&p_default[0]["boxes"]);
    let cus_boxes = varr(&p_custom_all[0]["boxes"]);
    assert!(!def_boxes.is_empty() && def_boxes.len() == cus_boxes.len());
    assert!(
        def_boxes.iter().zip(cus_boxes).any(|(a, b)| {
            a["class"] == b["class"]
                && a["score"] == b["score"]
                && (a["x1"] != b["x1"] || a["y1"] != b["y1"] || a["x2"] != b["x2"] || a["y2"] != b["y2"])
        }),
        "custom --edge-table must shift refined boxes cleanly"
    );

    // Thresholds calibrated with custom `--edge-table` warn when predicted with built-in table.
    let p_mismatch = run_ok(
        &[
            "predict",
            "--device",
            "cpu",
            "--model",
            s(&best),
            "--refine-edges",
            "--thresholds",
            s(&saved_th),
            s(&src_img),
        ],
        "--max-det 10",
    );
    let mismatch_msg = vs(&p_mismatch.last().unwrap()["thresholds"]["mismatch"]);
    assert!(mismatch_msg.contains("edge_table"), "{mismatch_msg}");
}
