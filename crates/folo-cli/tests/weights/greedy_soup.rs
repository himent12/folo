//! End-to-end integration tests for opt-in Greedy Validation-Guided Model Soup
//! (`folo weights soup --greedy-data`, Wortsman et al. ICML 2022).

use std::path::{Path, PathBuf};

use folo_core::Tensor;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_test_support::TestDir;
use serde_json::json;

use crate::common::{
    assert_described_args, assert_match, described_arg, folo_cmd, insert_meta_keys, run_cmd_json,
    save_tiny_model, tiny_model, write_files, write_rgb, write_synth_yolo,
};
use crate::pull::cached;
use crate::soup::{save_tiny_lut1_init_model, save_with_ema};
use crate::{
    CPU_BATCH, RECAL_BATCH, save_v2_pair, save_world_pair, soup, soup_data, soup_err, soup_err_msg, soup_ok,
    soup_prov,
};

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
    assert_described_args(
        &lines[0],
        &[
            (
                "greedy_data",
                json!({ "long": "--greedy-data", "type": "path", "conflicts_with": ["--weights"], "requires": [] }),
            ),
            ("weights", json!({ "conflicts_with": ["--greedy-data"] })),
            (
                "greedy_min_delta",
                json!({ "long": "--greedy-min-delta", "type": "number", "default": "0.0", "bounds": { "minimum": 0.0, "maximum": 1.0 }, "requires": ["--greedy-data"] }),
            ),
            ("half", json!({ "long": "--half", "type": "boolean", "requires": ["--greedy-data"] })),
            (
                "imgsz",
                json!({ "bounds": { "minimum": 32, "maximum": 8192, "multiple_of": 32 }, "when_present": { "--recalibrate-data": { "bounds": { "minimum": 64, "maximum": 8192, "multiple_of": 32 } } } }),
            ),
        ],
    );
    let arg = |name: &str| described_arg(&lines[0], name);
    for recal_only in ["recalibrate_batches", "seed"] {
        assert_eq!(arg(recal_only)["requires"], json!(["--recalibrate-data"]), "{recal_only}");
    }
    for shared in ["format", "batch", "imgsz", "device", "workers"] {
        assert_eq!(arg(shared)["requires"], json!([]), "{shared}");
        assert_eq!(arg(shared)["requires_any"], json!(["--greedy-data", "--recalibrate-data"]), "{shared}");
    }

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

fn save_quadrant_trio(dir: &Path, seeds: [u64; 3]) -> [PathBuf; 3] {
    let paths = [dir.join("good_a.folo"), dir.join("good_b.folo"), dir.join("corrupted_c.folo")];
    save_quadrant_model(&paths[0], seeds[0], [4.0, -10.0], 0.18, false);
    save_quadrant_model(&paths[1], seeds[1], [4.0, -10.0], -0.18, false);
    save_quadrant_model(&paths[2], seeds[2], [-10.0, 4.0], 3.0, false);
    paths
}

#[test]
fn weights_soup_greedy_ranks_selects_complementary_rejects_corrupted_and_honors_ema_and_fused() {
    let dir = TestDir::new("weights-greedy-e2e");
    let ds = dir.join("ds");
    write_quadrant_yolo(&ds);
    let [good_a, good_b, corrupted_c] = save_quadrant_trio(&dir, [1, 2, 3]);

    // 1. Pass candidates out of score order; verify ranking, selection, rejection, JSON, provenance, and --half CPU fallback.
    let out = dir.join("greedy-soup.folo");
    let (lines, stderr) = soup_ok(
        soup_data(&[&corrupted_c, &good_b, &good_a], &out, "--greedy-data", &ds, &CPU_BATCH)
            .args(["--format", "yolo", "--imgsz", "64", "--half"]),
    );
    assert!(
        lines.len() == 1 && stderr.contains("note: --half:") && stderr.contains("Greedy-souped 2/3"),
        "{stderr}"
    );

    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done", "path": folo_api::json::path(&out),
            "inputs": [folo_api::json::path(&good_a), folo_api::json::path(&good_b)],
            "weights": [0.5, 0.5], "sources": ["model", "model"], "arch": "folo-n", "task": "detect",
            "use_ema": true, "fused": false, "device": "cpu",
        }),
    );
    assert!(rec.get("recalibrated_layers").is_none());

    let g = &rec["greedy"];
    assert_match(
        g,
        json!({
            "data": folo_api::json::path(&ds), "min_delta": 0.0, "imgsz": 64, "batch": 2,
            "eval_dtype": "f32", "val_images": 2, "total_candidates": 3,
            "selected": [folo_api::json::path(&good_a), folo_api::json::path(&good_b)],
            "selected_indices": [2, 1],
        }),
    );
    let cands = g["candidates"].as_array().unwrap();
    let got_ranks: Vec<_> = cands.iter().map(|c| (c["index"].as_u64(), c["rank"].as_u64())).collect();
    assert_eq!(got_ranks, [(Some(2), Some(1)), (Some(1), Some(2)), (Some(0), Some(3))]);
    let (best_single, final_ap, delta_ap) = (
        g["best_single_map50_95"].as_f64().unwrap(),
        g["final_map50_95"].as_f64().unwrap(),
        g["delta_map50_95"].as_f64().unwrap(),
    );
    assert!(
        best_single > 0.5
            && final_ap > best_single
            && delta_ap > 0.1
            && (delta_ap - (final_ap - best_single)).abs() < 1e-6
    );

    let trials: Vec<_> = g["trials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t["step"].as_u64(), t["accepted"].as_bool()))
        .collect();
    assert_eq!(trials, [(Some(1), Some(true)), (Some(2), Some(false))]);

    let (opened, prov) = soup_prov(&out);
    assert!(!opened.metadata().fused && prov.get("bn_recalibrate").is_none());
    assert_match(
        &prov,
        json!({
            "inputs": ["good_a.folo", "good_b.folo"], "weights": [0.5, 0.5], "use_ema": true, "fuse_bn": false,
            "greedy": { "min_delta": 0.0, "selected": ["good_a.folo", "good_b.folo"], "selected_indices": [2, 1] }
        }),
    );
    assert!(folo_vision::Detector::open(&out).is_ok());

    // 2. Greedy-only allows `--imgsz 32` (VAL/INFER minimum without BN recalibration).
    let (lines, _) = soup_ok(
        soup_data(&[&good_a, &good_b], &dir.join("greedy-32.folo"), "--greedy-data", &ds, &CPU_BATCH)
            .args(["--imgsz", "32"]),
    );
    assert_eq!(lines[0]["greedy"]["imgsz"], json!(32));

    // 3. All-fused checkpoints are supported with `--greedy-data` alone (without `--recalibrate-data`).
    let (fa, fb, out_fused) =
        (dir.join("fused_a.folo"), dir.join("fused_b.folo"), dir.join("greedy-from-fused.folo"));
    save_quadrant_model(&fa, 1, [4.0, -10.0], 0.18, true);
    save_quadrant_model(&fb, 2, [4.0, -10.0], -0.18, true);
    let (lines, _) = soup_ok(&mut soup_data(&[&fa, &fb], &out_fused, "--greedy-data", &ds, &CPU_BATCH));
    assert_eq!(
        (&lines[0]["fused"], lines[0]["greedy"]["selected"].as_array().unwrap().len()),
        (&json!(true), 2)
    );
    assert!(folo_vision::Detector::open(&out_fused).unwrap().is_fused());

    // 4. EMA vs `--no-ema` on checkpoints: ckpt_ema_good has good EMA & bad live; ckpt_live_good is opposite.
    let (ckpt_ema_good, ckpt_live_good) = (dir.join("ckpt_ema_good.folo"), dir.join("ckpt_live_good.folo"));
    let (m_good, m_bad) =
        (build_quadrant_model(7, [4.0, -10.0], 0.18), build_quadrant_model(8, [-10.0, 4.0], 3.0));
    save_quadrant_ckpt(&ckpt_ema_good, &m_bad, &m_good);
    save_quadrant_ckpt(&ckpt_live_good, &m_good, &m_bad);

    for (name, no_ema, winner, src) in [
        ("greedy-ema.folo", false, &ckpt_ema_good, "ema"),
        ("greedy-live.folo", true, &ckpt_live_good, "model"),
    ] {
        let mut cmd =
            soup_data(&[&ckpt_live_good, &ckpt_ema_good], &dir.join(name), "--greedy-data", &ds, &CPU_BATCH);
        if no_ema {
            cmd.arg("--no-ema");
        }
        let (lines, _) = soup_ok(&mut cmd);
        assert_match(
            &lines[0],
            json!({ "inputs": [folo_api::json::path(winner)], "sources": [src], "weights": [1.0], "use_ema": !no_ema }),
        );
    }
}

#[test]
fn weights_soup_greedy_recal_fuse_single_winner_inplace_and_v2() {
    let dir = TestDir::new("weights-greedy-recal-single");
    let ds = dir.join("ds");
    write_quadrant_yolo(&ds);
    let [good_a, good_b, corrupted_c] = save_quadrant_trio(&dir, [11, 22, 33]);

    // 1. Force single winner (`--greedy-min-delta 1.0`) + `--recalibrate-data` + `--fuse-bn` + in-place `-o`.
    let inplace_dir = dir.join("inplace");
    std::fs::create_dir_all(&inplace_dir).unwrap();
    let inplace = inplace_dir.join("good_a.folo");
    std::fs::copy(&good_a, &inplace).unwrap();

    let (lines, stderr) = soup_ok(
        soup_data(&[&inplace, &good_b, &corrupted_c], &inplace, "--greedy-data", &ds, &RECAL_BATCH)
            .arg("--recalibrate-data")
            .arg(&ds)
            .args(["--greedy-min-delta", "1.0", "--imgsz", "64", "--seed", "7", "--fuse-bn"]),
    );
    assert_eq!(cached(&inplace_dir), ["good_a.folo"]);
    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done", "path": folo_api::json::path(&inplace), "inputs": [folo_api::json::path(&inplace)],
            "weights": [1.0], "fused": true, "recalibrated_batches": 1, "recalibrated_images": 2, "device": "cpu",
            "greedy": { "min_delta": 1.0, "selected": [folo_api::json::path(&inplace)], "selected_indices": [0], "delta_map50_95": 0.0 }
        }),
    );
    assert!(rec["recalibrated_layers"].as_u64().unwrap() > 0 && stderr.contains("recalibrated:"), "{stderr}");

    let (opened, prov) = soup_prov(&inplace);
    assert!(opened.metadata().fused);
    assert_match(
        &prov,
        json!({
            "inputs": ["good_a.folo"], "weights": [1.0], "fuse_bn": true,
            "bn_recalibrate": { "batches": 1, "images": 2, "imgsz": 64, "batch": 2, "seed": 7 },
            "greedy": { "min_delta": 1.0, "selected": ["good_a.folo"], "delta_map50_95": 0.0 },
        }),
    );
    assert!(folo_vision::Detector::open(&inplace).unwrap().is_fused());

    // 2. `folo2-n` supports `--greedy-data` + `--recalibrate-data` + `--fuse-bn` end to end.
    let [v2_a, v2_b] = save_v2_pair(&dir, ["v2_a.folo", "v2_b.folo"], &["circle", "square"], 64, [41, 42]);
    let v2_out = dir.join("v2-greedy-fused.folo");
    let (lines, _) = soup_ok(
        soup_data(&[&v2_a, &v2_b], &v2_out, "--greedy-data", &ds, &RECAL_BATCH)
            .arg("--recalibrate-data")
            .arg(&ds)
            .arg("--fuse-bn"),
    );
    assert_match(&lines[0], json!({ "arch": "folo2-n", "fused": true }));
    assert!(
        lines[0]["recalibrated_layers"].as_u64().unwrap() > 0
            && folo_vision::Detector::open(&v2_out).unwrap().is_fused()
    );
}

#[test]
fn weights_soup_greedy_errors_and_temp_hygiene() {
    let dir = TestDir::new("weights-greedy-err");
    let (ds, empty_val_ds) = (dir.join("ds"), dir.join("empty-val-ds"));
    write_quadrant_yolo(&ds);
    write_synth_yolo(&empty_val_ds, 2, 64, &["circle", "square"], 5, 0.0);

    let (m_n, m_s, fused, fused2, lut1, quant) = (
        dir.join("m_n.folo"),
        dir.join("m_s.folo"),
        dir.join("fused.folo"),
        dir.join("fused2.folo"),
        dir.join("lut1.folo"),
        dir.join("quant.folo"),
    );
    save_tiny_model(&m_n, &["circle", "square"], Some(64), 1);
    let mut ms = folo_vision::FoloModel::with_rng(
        ModelConfig::new("s", 2).unwrap(),
        &mut folo_core::rng::Rng::seed(2),
    )
    .unwrap();
    ms.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    ms.set_imgsz(64);
    ms.save(&m_s).unwrap();
    save_quadrant_model(&fused, 3, [4.0, -10.0], 0.0, true);
    save_quadrant_model(&fused2, 4, [4.0, -10.0], 0.0, true);
    save_tiny_lut1_init_model(&lut1);
    save_tiny_model(&quant, &["circle", "square"], Some(64), 5);
    insert_meta_keys(&quant, &[("folo.quant", "{}")]);
    let [w1, w2] = save_world_pair(&dir);

    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let (out, missing_ds) = (out_dir.join("soup.folo"), dir.join("no-such-dataset"));

    // 1. Incompatible architectures, mixed fused/unfused, LUT-packed, quantized, and non-detector inputs
    //    all fail upfront with `invalid_weights` BEFORE opening `--greedy-data`.
    for (a, b, needle) in [
        (&m_n, &m_s, "architectures"),
        (&m_n, &fused, "fused"),
        (&lut1, &m_n, "LUT-packed"),
        (&quant, &m_n, "quantized"),
        (&w1, &w2, "detection"),
    ] {
        soup_err_msg(
            &mut soup_data(&[a, b], &out, "--greedy-data", &missing_ds, &["--device", "cpu"]),
            1,
            "invalid_weights",
            needle,
        );
    }

    // 2. All-fused inputs rejected upfront when `--recalibrate-data` is combined with `--greedy-data`.
    soup_err_msg(
        soup_data(&[&fused, &fused2], &out, "--greedy-data", &ds, &["--device", "cpu"])
            .arg("--recalibrate-data")
            .arg(&ds),
        1,
        "invalid_weights",
        "fused",
    );

    // 3-4. Missing `--greedy-data` (exit 3) and empty `val` split (exit 1).
    soup_err(
        &mut soup_data(&[&m_n, &m_n], &out, "--greedy-data", &missing_ds, &["--device", "cpu"]),
        3,
        "dataset_not_found",
    );
    soup_err_msg(
        &mut soup_data(&[&m_n, &m_n], &out, "--greedy-data", &empty_val_ds, &["--device", "cpu"]),
        1,
        "invalid_dataset",
        "val",
    );
    assert!(cached(&out_dir).is_empty(), "stray files in out_dir: {:?}", cached(&out_dir));
}
