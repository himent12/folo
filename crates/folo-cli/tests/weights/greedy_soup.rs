//! End-to-end integration tests for opt-in Greedy Validation-Guided Model Soup
//! (`folo weights soup --greedy-data`, Wortsman et al. ICML 2022).

use std::path::Path;

use folo_core::Tensor;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use serde_json::json;

use crate::common::{
    Cli, assert_described_args, assert_match, described_arg, insert_meta_keys, save_tiny_model, tiny_model,
    varr, vf, vu, write_files, write_rgb, write_synth_yolo,
};
use crate::pull::cached;
use crate::soup::{save_tiny_lut1_init_model, save_with_ema};
use crate::{save_v2_pair, save_world_pair, soup_prov};

fn write_quadrant_yolo(root: &Path) {
    let labels = b"0 0.25 0.25 0.5 0.5\n0 0.75 0.25 0.5 0.5\n0 0.25 0.75 0.5 0.5\n0 0.75 0.75 0.5 0.5\n";
    for (split, rgb) in [("train", [110u8, 120, 130]), ("val", [120u8, 125, 130])] {
        for idx in 0..2 {
            write_rgb(&root.join(format!("images/{split}/{idx}.png")), 64, 64, rgb);
            write_files(&root.join(format!("labels/{split}")), &[(&format!("{idx}.txt"), labels)]);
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

fn build_quadrant_model(seed: u64, cls_bias: [f32; 2], dfl_shift: f32) -> folo_vision::FoloModel {
    let m = tiny_model(&["circle", "square"], Some(64), seed);
    let _g = folo_core::no_grad();
    let suppress_cls = Tensor::from_vec(vec![-10.0f32, -10.0], [2]).unwrap();
    let p5_cls = Tensor::from_vec(cls_bias.to_vec(), [2]).unwrap();
    let mut box_bias = vec![-20.0f32; 64];
    for side in 0..4 {
        (box_bias[side * 16], box_bias[side * 16 + 1]) = (-dfl_shift, dfl_shift);
    }
    let p5_box = Tensor::from_vec(box_bias, [64]).unwrap();
    for (name, p) in m.named_parameters() {
        if (name.starts_with("head.cls.") || name.starts_with("head.box.")) && name.ends_with(".out.weight") {
            p.copy_from(&Tensor::zeros(p.dims())).unwrap();
        } else if matches!(name.as_str(), "head.cls.p3.out.bias" | "head.cls.p4.out.bias") {
            p.copy_from(&suppress_cls).unwrap();
        } else if name == "head.cls.p5.out.bias" {
            p.copy_from(&p5_cls).unwrap();
        } else if name == "head.box.p5.out.bias" {
            p.copy_from(&p5_box).unwrap();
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

fn save_quadrant_trio(dir: &Path, seeds: [u64; 3]) {
    save_quadrant_model(&dir.join("good_a.folo"), seeds[0], [4.0, -10.0], 0.18, false);
    save_quadrant_model(&dir.join("good_b.folo"), seeds[1], [4.0, -10.0], -0.18, false);
    save_quadrant_model(&dir.join("corrupted_c.folo"), seeds[2], [-10.0, 4.0], 3.0, false);
}

#[test]
fn weights_soup_greedy_describe_and_cli_constraints() {
    let t = Cli::new("weights-greedy-cli-err");
    let desc = t.one("describe weights soup");
    assert_described_args(
        &desc,
        &[
            (
                "greedy_data",
                json!({"long": "--greedy-data", "type": "path", "conflicts_with": ["--weights"], "requires": []}),
            ),
            ("weights", json!({"conflicts_with": ["--greedy-data"]})),
            (
                "greedy_min_delta",
                json!({"long": "--greedy-min-delta", "type": "number", "default": "0.0", "bounds": {"minimum": 0.0, "maximum": 1.0}, "requires": ["--greedy-data"]}),
            ),
            (
                "top_k",
                json!({"long": "--top-k", "requires": ["--greedy-data"], "conflicts_with": ["--greedy-min-delta"], "bounds": {"minimum": 1}}),
            ),
            ("half", json!({"long": "--half", "type": "boolean", "requires": ["--greedy-data"]})),
            (
                "imgsz",
                json!({"bounds": {"minimum": 32, "maximum": 8192, "multiple_of": 32}, "when_present": {"--recalibrate-data": {"bounds": {"minimum": 64, "maximum": 8192, "multiple_of": 32}}}}),
            ),
        ],
    );
    for r in ["recalibrate_batches", "seed"] {
        assert_eq!(described_arg(&desc, r)["requires"], json!(["--recalibrate-data"]));
    }
    let shared = json!({"requires": [], "requires_any": ["--greedy-data", "--recalibrate-data"]});
    for sh in ["format", "batch", "imgsz", "device", "workers"] {
        assert_match(described_arg(&desc, sh), shared.clone());
    }

    let s = t.sub("weights soup @a.folo @b.folo -o @out.folo");
    s.usages(&[
        "--greedy-data ds --weights 0.5,0.5",
        "--greedy-min-delta 0.01",
        "--top-k 1",
        "--greedy-data ds --top-k 0",
        "--greedy-data ds --top-k 3",
        "--greedy-data ds --top-k 2 --greedy-min-delta 0",
        "--half",
        "--greedy-data ds --recalibrate-batches 4",
        "--greedy-data ds --seed 1",
        "--greedy-data ds --greedy-min-delta -0.1",
        "--greedy-data ds --greedy-min-delta 1.5",
        "--greedy-data ds --greedy-min-delta NaN",
    ]);
    let (code, lines, _) = crate::common::run_cmd_json(s.cmd("", true).args(["--greedy-data", ""]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")));
}

#[test]
fn weights_soup_top_k_averages_ranked_inputs_without_greedy_trials() {
    let t = Cli::new("weights-top-k");
    write_quadrant_yolo(&t.join("ds"));
    save_quadrant_trio(&t, [1, 2, 3]);
    let s = t.sub("weights soup @corrupted_c.folo @good_b.folo @good_a.folo -o @soup.folo --greedy-data @ds --device cpu --workers 0 --imgsz 64");
    for (k, indices) in [(1, vec![2]), (2, vec![2, 1]), (3, vec![2, 1, 0])] {
        let rec = s.one(&format!("--top-k {k}"));
        let (soup, prov) = soup_prov(&t.join("soup.folo"));
        let bias = soup.tensor("head.cls.p5.out.bias").unwrap().to_vec::<f32>().unwrap();
        assert!((bias[0] - if k == 3 { -2.0 / 3.0 } else { 4.0 }).abs() < 1e-6);
        for g in [&rec["greedy"], &prov["greedy"]] {
            assert_match(g, json!({"top_k": k, "selected_indices": indices, "trials": []}));
            assert!(g.get("min_delta").is_none());
        }
        let weights = varr(&rec["weights"]);
        assert!(weights.len() == k && weights.iter().all(|w| (vf(w) - 1.0 / k as f64).abs() < 1e-6));
    }
}

#[test]
fn weights_soup_greedy_ranks_selects_complementary_rejects_corrupted_and_honors_ema_and_fused() {
    let t = Cli::new("weights-greedy-e2e")
        .prefix("weights soup")
        .suffix("--greedy-data @ds --batch 2 --device cpu --workers 0");
    write_quadrant_yolo(&t.join("ds"));
    save_quadrant_trio(&t, [1, 2, 3]);
    let jp = |rel: &str| folo_api::json::path(t.join(rel));

    let (lines, stderr) = t.both(
        "@corrupted_c.folo @good_b.folo @good_a.folo -o @greedy-soup.folo --format yolo --imgsz 64 --half",
    );
    assert!(
        lines.len() == 1 && stderr.contains("note: --half:") && stderr.contains("Greedy-souped 2/3"),
        "{stderr}"
    );
    let rec = &lines[0];
    let want = json!({
        "event": "done", "path": jp("greedy-soup.folo"),
        "inputs": [jp("good_a.folo"), jp("good_b.folo")], "weights": [0.5, 0.5],
        "sources": ["model", "model"], "arch": "folo-n", "task": "detect", "use_ema": true, "fused": false, "device": "cpu",
        "greedy": {
            "data": jp("ds"), "min_delta": 0.0, "imgsz": 64, "batch": 2, "eval_dtype": "f32",
            "val_images": 2, "total_candidates": 3, "selected": [jp("good_a.folo"), jp("good_b.folo")], "selected_indices": [2, 1],
        },
    });
    assert_match(rec, want);
    assert!(rec.get("recalibrated_layers").is_none());

    let g = &rec["greedy"];
    assert_eq!(
        varr(&g["candidates"]).iter().map(|c| (c["index"].as_u64(), c["rank"].as_u64())).collect::<Vec<_>>(),
        [(Some(2), Some(1)), (Some(1), Some(2)), (Some(0), Some(3))]
    );
    let (best_single, final_ap, delta_ap) =
        (vf(&g["best_single_map50_95"]), vf(&g["final_map50_95"]), vf(&g["delta_map50_95"]));
    assert!(
        best_single > 0.5
            && final_ap > best_single
            && delta_ap > 0.1
            && (delta_ap - (final_ap - best_single)).abs() < 1e-6
    );
    assert_eq!(
        varr(&g["trials"])
            .iter()
            .map(|tr| (tr["step"].as_u64(), tr["accepted"].as_bool()))
            .collect::<Vec<_>>(),
        [(Some(1), Some(true)), (Some(2), Some(false))]
    );

    let (opened, prov) = soup_prov(&t.join("greedy-soup.folo"));
    assert!(
        !opened.metadata().fused
            && prov.get("bn_recalibrate").is_none()
            && folo_vision::Detector::open(t.join("greedy-soup.folo")).is_ok()
    );
    assert_match(
        &prov,
        json!({"inputs": ["good_a.folo", "good_b.folo"], "weights": [0.5, 0.5], "use_ema": true, "fuse_bn": false}),
    );
    assert_match(
        &prov["greedy"],
        json!({"min_delta": 0.0, "selected": ["good_a.folo", "good_b.folo"], "selected_indices": [2, 1]}),
    );

    assert_eq!(t.ok("@good_a.folo @good_b.folo -o @greedy-32.folo --imgsz 32")["greedy"]["imgsz"], 32);

    save_quadrant_model(&t.join("fused_a.folo"), 1, [4.0, -10.0], 0.18, true);
    save_quadrant_model(&t.join("fused_b.folo"), 2, [4.0, -10.0], -0.18, true);
    let gf = t.ok("@fused_a.folo @fused_b.folo -o @greedy-from-fused.folo");
    assert!(
        gf["fused"] == true
            && varr(&gf["greedy"]["selected"]).len() == 2
            && folo_vision::Detector::open(t.join("greedy-from-fused.folo")).unwrap().is_fused()
    );

    let (m_good, m_bad) =
        (build_quadrant_model(7, [4.0, -10.0], 0.18), build_quadrant_model(8, [-10.0, 4.0], 3.0));
    for (file, live, ema) in
        [("ckpt_ema_good.folo", &m_bad, &m_good), ("ckpt_live_good.folo", &m_good, &m_bad)]
    {
        save_with_ema(&t.join(file), live, ema, tiny_model(&["circle", "square"], Some(64), 99));
    }
    for (name, extra, winner, src, use_ema) in [
        ("greedy-ema.folo", "", "ckpt_ema_good.folo", "ema", true),
        ("greedy-live.folo", " --no-ema", "ckpt_live_good.folo", "model", false),
    ] {
        let r = t.ok(&format!("@ckpt_live_good.folo @ckpt_ema_good.folo -o @{name}{extra}"));
        assert_match(
            &r,
            json!({"inputs": [jp(winner)], "sources": [src], "weights": [1.0], "use_ema": use_ema}),
        );
    }
}

#[test]
fn weights_soup_greedy_recal_fuse_single_winner_inplace_and_v2() {
    let t = Cli::new("weights-greedy-recal-single")
        .prefix("weights soup")
        .suffix("--greedy-data @ds --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0 --fuse-bn");
    write_quadrant_yolo(&t.join("ds"));
    save_quadrant_trio(&t, [11, 22, 33]);
    std::fs::create_dir_all(t.join("inplace")).unwrap();
    let inplace = t.join("inplace/good_a.folo");
    std::fs::copy(t.join("good_a.folo"), &inplace).unwrap();
    let inp_p = folo_api::json::path(&inplace);

    let (lines, stderr) = t.both("@inplace/good_a.folo @good_b.folo @corrupted_c.folo -o @inplace/good_a.folo --greedy-min-delta 1.0 --imgsz 64 --seed 7");
    assert_eq!(cached(&t.join("inplace")), ["good_a.folo"], "{stderr}");
    let want = json!({
        "event": "done", "path": inp_p, "inputs": [inp_p], "weights": [1.0], "fused": true,
        "recalibrated_batches": 1, "recalibrated_images": 2, "device": "cpu",
        "greedy": {"min_delta": 1.0, "selected": [inp_p], "selected_indices": [0], "delta_map50_95": 0.0},
    });
    assert_match(&lines[0], want);
    assert!(vu(&lines[0]["recalibrated_layers"]) > 0 && stderr.contains("recalibrated:"), "{stderr}");

    let (opened, prov) = soup_prov(&inplace);
    assert!(opened.metadata().fused && folo_vision::Detector::open(&inplace).unwrap().is_fused());
    let want = json!({
        "inputs": ["good_a.folo"], "weights": [1.0], "fuse_bn": true,
        "bn_recalibrate": {"batches": 1, "images": 2, "imgsz": 64, "batch": 2, "seed": 7},
        "greedy": {"min_delta": 1.0, "selected": ["good_a.folo"], "delta_map50_95": 0.0},
    });
    assert_match(&prov, want);

    save_v2_pair(&t, ["v2_a.folo", "v2_b.folo"], &["circle", "square"], 64, [41, 42]);
    let v2 = t.ok("@v2_a.folo @v2_b.folo -o @v2-greedy-fused.folo");
    assert_match(&v2, json!({"arch": "folo2-n", "fused": true}));
    assert!(
        vu(&v2["recalibrated_layers"]) > 0
            && folo_vision::Detector::open(t.join("v2-greedy-fused.folo")).unwrap().is_fused()
    );
}

#[test]
fn weights_soup_greedy_errors_and_temp_hygiene() {
    let t = Cli::new("weights-greedy-err").prefix("weights soup").suffix("--device cpu");
    write_quadrant_yolo(&t.join("ds"));
    write_synth_yolo(&t.join("empty-val-ds"), 2, 64, &["circle", "square"], 5, 0.0);

    save_tiny_model(&t.join("m_n.folo"), &["circle", "square"], Some(64), 1);
    let mut ms = folo_vision::FoloModel::with_rng(
        ModelConfig::new("s", 2).unwrap(),
        &mut folo_core::rng::Rng::seed(2),
    )
    .unwrap();
    ms.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    ms.set_imgsz(64);
    ms.save(t.join("m_s.folo")).unwrap();
    save_quadrant_model(&t.join("fused.folo"), 3, [4.0, -10.0], 0.0, true);
    save_quadrant_model(&t.join("fused2.folo"), 4, [4.0, -10.0], 0.0, true);
    save_tiny_lut1_init_model(&t.join("lut1.folo"));
    save_tiny_model(&t.join("quant.folo"), &["circle", "square"], Some(64), 5);
    insert_meta_keys(&t.join("quant.folo"), &[("folo.quant", "{}")]);
    save_world_pair(&t);
    std::fs::create_dir_all(t.join("out")).unwrap();

    for (needle, inputs, data) in [
        ("architectures", "@m_n.folo @m_s.folo", "@no-such-dataset"),
        ("fused", "@m_n.folo @fused.folo", "@no-such-dataset"),
        ("LUT-packed", "@lut1.folo @m_n.folo", "@no-such-dataset"),
        ("quantized", "@quant.folo @m_n.folo", "@no-such-dataset"),
        ("detection", "@w1.folo @w2.folo", "@no-such-dataset"),
        ("fused", "@fused.folo @fused2.folo", "@ds --recalibrate-data @ds"),
    ] {
        t.err_msg(1, "invalid_weights", needle, &format!("{inputs} -o @out/soup.folo --greedy-data {data}"));
    }
    let s = t.sub("@m_n.folo @m_n.folo -o @out/soup.folo");
    s.err(3, "dataset_not_found", "--greedy-data @no-such-dataset");
    s.err_msg(1, "invalid_dataset", "val", "--greedy-data @empty-val-ds");
    assert!(cached(&t.join("out")).is_empty());
}
