//! End-to-end integration tests for opt-in Greedy Validation-Guided Model Soup
//! (`folo weights soup --greedy-data`, Wortsman et al. ICML 2022).

use std::path::Path;

use folo_core::Tensor;
use folo_nn::Module;
use folo_nn::io::{ModelConfig, ModelFile};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{
    assert_match, described_arg, edit_folo_meta, folo_cmd, run_cmd_json, save_tiny_model, save_tiny_world,
    tiny_model, vs, write_files, write_rgb, write_synth_yolo,
};
use crate::pull::cached;
use crate::soup::{save_tiny_lut1_init_model, save_tiny_v2_model, save_with_ema};
use crate::{CPU_BATCH, RECAL_BATCH, soup, soup_err, soup_ok};

/// Writes a deterministic 2-train / 2-val 64×64 YOLO dataset where each image contains four exact
/// quadrant class-0 boxes aligned with P5's 2×2 stride-32 anchor grid.
fn write_quadrant_yolo(root: &Path) {
    let labels = "0 0.25 0.25 0.5 0.5\n0 0.75 0.25 0.5 0.5\n0 0.25 0.75 0.5 0.5\n0 0.75 0.75 0.5 0.5\n";
    for (split, rgb) in [("train", [110u8, 120, 130]), ("val", [120u8, 125, 130])] {
        for idx in 0..2 {
            write_rgb(&root.join(format!("images/{split}/{idx}.png")), 64, 64, rgb);
            write_files(&root.join(format!("labels/{split}")), &[(&format!("{idx}.txt"), labels.as_bytes())]);
        }
    }
    write_files(
        root,
        &[(
            "data.yaml",
            b"path: .\ntrain: images/train\nval: images/val\nnames:\n  0: circle\n  1: square\n",
        )],
    );
}

/// Builds a tiny `folo-n` detector with controlled P5 head output biases so `mAP50-95` is deterministic
/// and linear bias averaging produces predictable improvement / degradation on `write_quadrant_yolo`.
fn build_quadrant_model(seed: u64, cls_bias: [f32; 2], dfl_shift: f32) -> folo_vision::FoloModel {
    let m = tiny_model(&["circle", "square"], Some(64), seed);
    let _g = folo_core::no_grad();
    for (name, p) in m.named_parameters() {
        if (name.starts_with("head.cls.") || name.starts_with("head.box.")) && name.ends_with(".out.weight") {
            let z = Tensor::zeros(p.dims());
            p.copy_from(&z).unwrap();
        }
    }
    let suppress_cls = Tensor::from_vec(vec![-10.0f32, -10.0], [2]).unwrap();
    let p5_cls = Tensor::from_vec(cls_bias.to_vec(), [2]).unwrap();
    let mut box_bias = vec![-20.0f32; 64];
    for side in 0..4 {
        box_bias[side * 16] = -dfl_shift;
        box_bias[side * 16 + 1] = dfl_shift;
    }
    let p5_box = Tensor::from_vec(box_bias, [64]).unwrap();
    for (name, p) in m.named_parameters() {
        match name.as_str() {
            "head.cls.p3.out.bias" | "head.cls.p4.out.bias" => p.copy_from(&suppress_cls).unwrap(),
            "head.cls.p5.out.bias" => p.copy_from(&p5_cls).unwrap(),
            "head.box.p5.out.bias" => p.copy_from(&p5_box).unwrap(),
            _ => {}
        }
    }
    m
}

fn save_quadrant_model(path: &Path, seed: u64, cls_bias: [f32; 2], dfl_shift: f32, fuse: bool) {
    let mut m = build_quadrant_model(seed, cls_bias, dfl_shift);
    if fuse {
        m.fuse().unwrap();
    }
    m.save(path).unwrap();
}

fn save_quadrant_ckpt(path: &Path, live: &folo_vision::FoloModel, ema_src: &folo_vision::FoloModel) {
    let shadow = tiny_model(&["circle", "square"], Some(64), 99);
    save_with_ema(path, live, ema_src, shadow);
}

#[test]
fn weights_soup_greedy_describe_and_cli_constraints() {
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(["describe", "weights", "soup", "--json"]));
    assert_eq!((code, lines.len()), (0, 1), "{stderr}");
    let arg = |name: &str| described_arg(&lines[0], name);

    assert_match(
        arg("greedy_data"),
        json!({ "long": "--greedy-data", "type": "path", "conflicts_with": ["--weights"], "requires": [] }),
    );
    assert_eq!(arg("weights")["conflicts_with"], json!(["--greedy-data"]));
    assert_match(
        arg("greedy_min_delta"),
        json!({
            "long": "--greedy-min-delta",
            "type": "number",
            "default": "0.0",
            "bounds": { "minimum": 0.0, "maximum": 1.0 },
            "requires": ["--greedy-data"],
        }),
    );
    assert_match(arg("half"), json!({ "long": "--half", "type": "boolean", "requires": ["--greedy-data"] }));
    for recal_only in ["recalibrate_batches", "seed"] {
        assert_eq!(arg(recal_only)["requires"], json!(["--recalibrate-data"]), "{recal_only}");
    }
    for shared in ["format", "batch", "imgsz", "device", "workers"] {
        assert_eq!(arg(shared)["requires"], json!([]), "{shared}");
        assert_eq!(arg(shared)["requires_any"], json!(["--greedy-data", "--recalibrate-data"]), "{shared}");
    }
    assert_eq!(arg("imgsz")["bounds"], json!({ "minimum": 32, "maximum": 8192, "multiple_of": 32 }));
    assert_eq!(
        arg("imgsz")["when_present"]["--recalibrate-data"]["bounds"],
        json!({ "minimum": 64, "maximum": 8192, "multiple_of": 32 })
    );

    // Clap & upfront usage rejections.
    let dir = TestDir::new("weights-greedy-cli-err");
    let a = dir.join("a.folo");
    let b = dir.join("b.folo");
    let out = dir.join("out.folo");
    for extra in [
        &["--greedy-data", "ds", "--weights", "0.5,0.5"][..],
        &["--greedy-min-delta", "0.01"],
        &["--half"],
        &["--greedy-data", "ds", "--recalibrate-batches", "4"],
        &["--greedy-data", "ds", "--seed", "1"],
        &["--greedy-data", "ds", "--greedy-min-delta", "-0.1"],
        &["--greedy-data", "ds", "--greedy-min-delta", "1.5"],
        &["--greedy-data", "ds", "--greedy-min-delta", "NaN"],
        &["--greedy-data", ""],
    ] {
        soup_err(soup(&[&a, &b], &out).args(extra), 2, "usage");
    }
}

#[test]
fn weights_soup_greedy_ranks_selects_complementary_rejects_corrupted_and_honors_ema_and_fused() {
    let dir = TestDir::new("weights-greedy-e2e");
    let ds = dir.join("ds");
    write_quadrant_yolo(&ds);

    let good_a = dir.join("good_a.folo");
    let good_b = dir.join("good_b.folo");
    let corrupted_c = dir.join("corrupted_c.folo");
    // good_a (+0.18 shift) ~0.7 mAP50-95, good_b (-0.18 shift) ~0.4 mAP50-95,
    // avg(good_a, good_b) cancels shift -> ~1.0 mAP50-95, corrupted_c (wrong class, +3.0 shift) = 0.0.
    save_quadrant_model(&good_a, 1, [4.0, -10.0], 0.18, false);
    save_quadrant_model(&good_b, 2, [4.0, -10.0], -0.18, false);
    save_quadrant_model(&corrupted_c, 3, [-10.0, 4.0], 3.0, false);

    // 1. Pass candidates out of score order; verify ranking, selection, rejection, JSON, provenance, and --half CPU fallback.
    let out = dir.join("greedy-soup.folo");
    let (lines, stderr) =
        soup_ok(soup(&[&corrupted_c, &good_b, &good_a], &out).arg("--greedy-data").arg(&ds).args([
            "--format",
            "yolo",
            "--batch",
            "2",
            "--imgsz",
            "64",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--half",
        ]));
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(stderr.contains("note: --half:"), "expected CPU --half fallback note: {stderr}");
    assert!(stderr.contains("Greedy-souped 2/3"), "{stderr}");

    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done",
            "path": folo_api::json::path(&out),
            "inputs": [folo_api::json::path(&good_a), folo_api::json::path(&good_b)],
            "weights": [0.5, 0.5],
            "sources": ["model", "model"],
            "arch": "folo-n",
            "task": "detect",
            "use_ema": true,
            "fused": false,
            "device": "cpu",
        }),
    );
    assert!(rec.get("recalibrated_layers").is_none(), "no recalibration requested: {rec}");

    let g = &rec["greedy"];
    assert_match(
        g,
        json!({
            "data": folo_api::json::path(&ds),
            "min_delta": 0.0,
            "imgsz": 64,
            "batch": 2,
            "eval_dtype": "f32",
            "val_images": 2,
            "total_candidates": 3,
            "selected": [folo_api::json::path(&good_a), folo_api::json::path(&good_b)],
            "selected_indices": [2, 1],
        }),
    );
    let cands = g["candidates"].as_array().unwrap();
    assert_eq!(cands.len(), 3);
    assert_eq!(
        (cands[0]["index"].as_u64(), cands[0]["rank"].as_u64()),
        (Some(2), Some(1)),
        "good_a must rank 1st: {cands:?}"
    );
    assert_eq!(
        (cands[1]["index"].as_u64(), cands[1]["rank"].as_u64()),
        (Some(1), Some(2)),
        "good_b must rank 2nd: {cands:?}"
    );
    assert_eq!(
        (cands[2]["index"].as_u64(), cands[2]["rank"].as_u64()),
        (Some(0), Some(3)),
        "corrupted_c must rank 3rd: {cands:?}"
    );
    let best_single = g["best_single_map50_95"].as_f64().unwrap();
    let final_ap = g["final_map50_95"].as_f64().unwrap();
    let delta_ap = g["delta_map50_95"].as_f64().unwrap();
    assert!(best_single > 0.5 && final_ap > best_single && delta_ap > 0.1, "{g}");
    assert!((delta_ap - (final_ap - best_single)).abs() < 1e-6);

    let trials = g["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    assert_eq!((trials[0]["step"].as_u64(), trials[0]["accepted"].as_bool()), (Some(1), Some(true)));
    assert_eq!((trials[1]["step"].as_u64(), trials[1]["accepted"].as_bool()), (Some(2), Some(false)));

    let opened = ModelFile::open(&out).unwrap();
    assert!(!opened.metadata().fused);
    let prov: Value = serde_json::from_str(&opened.metadata().extra["folo.soup"]).unwrap();
    assert_match(
        &prov,
        json!({
            "inputs": ["good_a.folo", "good_b.folo"],
            "weights": [0.5, 0.5],
            "use_ema": true,
            "fuse_bn": false,
            "greedy": {
                "min_delta": 0.0,
                "selected": ["good_a.folo", "good_b.folo"],
                "selected_indices": [2, 1],
            }
        }),
    );
    assert!(prov.get("bn_recalibrate").is_none());
    assert!(folo_vision::Detector::open(&out).is_ok());

    // 2. Greedy-only allows `--imgsz 32` (VAL/INFER minimum without BN recalibration).
    let out_32 = dir.join("greedy-32.folo");
    let (lines, _) = soup_ok(
        soup(&[&good_a, &good_b], &out_32)
            .arg("--greedy-data")
            .arg(&ds)
            .args(["--imgsz", "32"])
            .args(CPU_BATCH),
    );
    assert_eq!(lines[0]["greedy"]["imgsz"], json!(32));

    // 3. All-fused checkpoints are supported with `--greedy-data` alone (without `--recalibrate-data`).
    let fa = dir.join("fused_a.folo");
    let fb = dir.join("fused_b.folo");
    save_quadrant_model(&fa, 1, [4.0, -10.0], 0.18, true);
    save_quadrant_model(&fb, 2, [4.0, -10.0], -0.18, true);
    let out_fused = dir.join("greedy-from-fused.folo");
    let (lines, _) = soup_ok(soup(&[&fa, &fb], &out_fused).arg("--greedy-data").arg(&ds).args(CPU_BATCH));
    assert_eq!(lines[0]["fused"], json!(true));
    assert_eq!(lines[0]["greedy"]["selected"].as_array().unwrap().len(), 2);
    assert!(folo_vision::Detector::open(&out_fused).unwrap().is_fused());

    // 4. EMA vs `--no-ema` on checkpoints: ckpt_ema_good has good EMA & bad live; ckpt_live_good is opposite.
    let ckpt_ema_good = dir.join("ckpt_ema_good.folo");
    let ckpt_live_good = dir.join("ckpt_live_good.folo");
    let m_good = build_quadrant_model(7, [4.0, -10.0], 0.18);
    let m_bad = build_quadrant_model(8, [-10.0, 4.0], 3.0);
    save_quadrant_ckpt(&ckpt_ema_good, &m_bad, &m_good);
    save_quadrant_ckpt(&ckpt_live_good, &m_good, &m_bad);

    let out_ema = dir.join("greedy-ema.folo");
    let (lines, _) = soup_ok(
        soup(&[&ckpt_live_good, &ckpt_ema_good], &out_ema).arg("--greedy-data").arg(&ds).args(CPU_BATCH),
    );
    assert_match(
        &lines[0],
        json!({
            "inputs": [folo_api::json::path(&ckpt_ema_good)],
            "sources": ["ema"],
            "weights": [1.0],
            "use_ema": true,
        }),
    );

    let out_live = dir.join("greedy-live.folo");
    let (lines, _) = soup_ok(
        soup(&[&ckpt_live_good, &ckpt_ema_good], &out_live)
            .arg("--no-ema")
            .arg("--greedy-data")
            .arg(&ds)
            .args(CPU_BATCH),
    );
    assert_match(
        &lines[0],
        json!({
            "inputs": [folo_api::json::path(&ckpt_live_good)],
            "sources": ["model"],
            "weights": [1.0],
            "use_ema": false,
        }),
    );
}

#[test]
fn weights_soup_greedy_recal_fuse_single_winner_inplace_and_v2() {
    let dir = TestDir::new("weights-greedy-recal-single");
    let ds = dir.join("ds");
    write_quadrant_yolo(&ds);

    let good_a = dir.join("good_a.folo");
    let good_b = dir.join("good_b.folo");
    let corrupted_c = dir.join("corrupted_c.folo");
    save_quadrant_model(&good_a, 11, [4.0, -10.0], 0.18, false);
    save_quadrant_model(&good_b, 22, [4.0, -10.0], -0.18, false);
    save_quadrant_model(&corrupted_c, 33, [-10.0, 4.0], 3.0, false);

    // 1. Force single winner (`--greedy-min-delta 1.0`) + `--recalibrate-data` + `--fuse-bn` + in-place `-o`.
    let inplace_dir = dir.join("inplace");
    std::fs::create_dir_all(&inplace_dir).unwrap();
    let inplace = inplace_dir.join("good_a.folo");
    std::fs::copy(&good_a, &inplace).unwrap();

    let (lines, stderr) = soup_ok(
        soup(&[&inplace, &good_b, &corrupted_c], &inplace)
            .arg("--greedy-data")
            .arg(&ds)
            .args(["--greedy-min-delta", "1.0"])
            .arg("--recalibrate-data")
            .arg(&ds)
            .args([
                "--recalibrate-batches",
                "1",
                "--batch",
                "2",
                "--imgsz",
                "64",
                "--device",
                "cpu",
                "--workers",
                "0",
                "--seed",
                "7",
                "--fuse-bn",
            ]),
    );
    assert_eq!(cached(&inplace_dir), ["good_a.folo"]);
    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done",
            "path": folo_api::json::path(&inplace),
            "inputs": [folo_api::json::path(&inplace)],
            "weights": [1.0],
            "fused": true,
            "recalibrated_batches": 1,
            "recalibrated_images": 2,
            "device": "cpu",
            "greedy": {
                "min_delta": 1.0,
                "selected": [folo_api::json::path(&inplace)],
                "selected_indices": [0],
                "delta_map50_95": 0.0,
            }
        }),
    );
    assert!(rec["recalibrated_layers"].as_u64().unwrap() > 0);
    assert!(stderr.contains("recalibrated:"), "{stderr}");

    let opened = ModelFile::open(&inplace).unwrap();
    assert!(opened.metadata().fused);
    let prov: Value = serde_json::from_str(&opened.metadata().extra["folo.soup"]).unwrap();
    assert_match(
        &prov,
        json!({
            "inputs": ["good_a.folo"],
            "weights": [1.0],
            "fuse_bn": true,
            "bn_recalibrate": { "batches": 1, "images": 2, "imgsz": 64, "batch": 2, "seed": 7 },
            "greedy": { "min_delta": 1.0, "selected": ["good_a.folo"], "delta_map50_95": 0.0 },
        }),
    );
    assert!(folo_vision::Detector::open(&inplace).unwrap().is_fused());

    // 2. `folo2-n` supports `--greedy-data` + `--recalibrate-data` + `--fuse-bn` end to end.
    let v2_a = dir.join("v2_a.folo");
    let v2_b = dir.join("v2_b.folo");
    save_tiny_v2_model(&v2_a, &["circle", "square"], 64, 41);
    save_tiny_v2_model(&v2_b, &["circle", "square"], 64, 42);
    let v2_out = dir.join("v2-greedy-fused.folo");
    let (lines, _) = soup_ok(
        soup(&[&v2_a, &v2_b], &v2_out)
            .arg("--greedy-data")
            .arg(&ds)
            .arg("--recalibrate-data")
            .arg(&ds)
            .args(RECAL_BATCH)
            .arg("--fuse-bn"),
    );
    assert_eq!(lines[0]["arch"], json!("folo2-n"));
    assert_eq!(lines[0]["fused"], json!(true));
    assert!(lines[0]["recalibrated_layers"].as_u64().unwrap() > 0);
    assert!(folo_vision::Detector::open(&v2_out).unwrap().is_fused());
}

#[test]
fn weights_soup_greedy_errors_and_temp_hygiene() {
    let dir = TestDir::new("weights-greedy-err");
    let ds = dir.join("ds");
    write_quadrant_yolo(&ds);
    let empty_val_ds = dir.join("empty-val-ds");
    write_synth_yolo(&empty_val_ds, 2, 64, &["circle", "square"], 5, 0.0);

    let m_n = dir.join("m_n.folo");
    save_tiny_model(&m_n, &["circle", "square"], Some(64), 1);

    // Different architecture (`folo-s` vs `folo-n`).
    let m_s = dir.join("m_s.folo");
    {
        let mut m = folo_vision::FoloModel::with_rng(
            ModelConfig::new("s", 2).unwrap(),
            &mut folo_core::rng::Rng::seed(2),
        )
        .unwrap();
        m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
        m.set_imgsz(64);
        m.save(&m_s).unwrap();
    }

    let fused = dir.join("fused.folo");
    save_quadrant_model(&fused, 3, [4.0, -10.0], 0.0, true);
    let fused2 = dir.join("fused2.folo");
    save_quadrant_model(&fused2, 4, [4.0, -10.0], 0.0, true);

    let lut1 = dir.join("lut1.folo");
    save_tiny_lut1_init_model(&lut1);

    let quant = dir.join("quant.folo");
    save_tiny_model(&quant, &["circle", "square"], Some(64), 5);
    edit_folo_meta(&quant, |m| {
        m.insert("folo.quant".into(), "{}".into());
    });

    let w1 = dir.join("w1.folo");
    let w2 = dir.join("w2.folo");
    save_tiny_world(&w1, "arena", false, None, true, 1);
    save_tiny_world(&w2, "arena", false, None, true, 2);

    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.join("soup.folo");
    let missing_ds = dir.join("no-such-dataset");

    // 1. Incompatible architectures, mixed fused/unfused, LUT-packed, quantized, and non-detector inputs
    //    all fail upfront with `invalid_weights` BEFORE opening `--greedy-data`.
    for (a, b, needle) in [
        (&m_n, &m_s, "architectures"),
        (&m_n, &fused, "fused"),
        (&lut1, &m_n, "LUT-packed"),
        (&quant, &m_n, "quantized"),
        (&w1, &w2, "detection"),
    ] {
        let (lines, _) = soup_err(
            soup(&[a, b], &out).arg("--greedy-data").arg(&missing_ds).args(["--device", "cpu"]),
            1,
            "invalid_weights",
        );
        assert!(vs(&lines[0]["error"]["message"]).contains(needle), "want `{needle}` in {lines:?}");
    }

    // 2. All-fused inputs rejected upfront when `--recalibrate-data` is combined with `--greedy-data`.
    let (lines, _) = soup_err(
        soup(&[&fused, &fused2], &out)
            .arg("--greedy-data")
            .arg(&ds)
            .arg("--recalibrate-data")
            .arg(&ds)
            .args(["--device", "cpu"]),
        1,
        "invalid_weights",
    );
    assert!(vs(&lines[0]["error"]["message"]).contains("fused"), "{lines:?}");

    // 3. Missing `--greedy-data` fails with `dataset_not_found` (exit 3).
    soup_err(
        soup(&[&m_n, &m_n], &out).arg("--greedy-data").arg(&missing_ds).args(["--device", "cpu"]),
        3,
        "dataset_not_found",
    );

    // 4. Empty `val` split fails with `invalid_dataset` (exit 1).
    let (lines, _) = soup_err(
        soup(&[&m_n, &m_n], &out).arg("--greedy-data").arg(&empty_val_ds).args(["--device", "cpu"]),
        1,
        "invalid_dataset",
    );
    assert!(vs(&lines[0]["error"]["message"]).contains("val"), "{lines:?}");

    assert!(cached(&out_dir).is_empty(), "stray files in out_dir: {:?}", cached(&out_dir));
}
