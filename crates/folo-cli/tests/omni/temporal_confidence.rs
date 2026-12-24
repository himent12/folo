//! End-to-end CLI integration tests for `folo omni detect --temporal-confidence` on deterministic
//! CPU (`tiny-test`, `32x32`) fixtures.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniWeightsMeta, save_omni_weights};
use folo_test_support::TestDir;
use folo_world::OdeSolver;
use serde_json::json;

use crate::common::{assert_match, cmd_json, s, save_tiny_omni, varr, write_rgb};

#[test]
fn omni_detect_temporal_confidence_stream_and_default_unchanged() {
    let dir = TestDir::new("cli-omni-temporal-confidence");
    let model_path = dir.join("tiny_omni_tc.folo");

    // Save a tiny-test omni model with boosted classification bias so multiple candidate boxes
    // survive decode on every frame.
    let (cfg, space) = save_tiny_omni(&model_path, "arena", 2, false, true, false, None, 19);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(19)).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                let len = p.dims()[0];
                let vals: Vec<f32> = (0..len).map(|i| 0.45 - 0.1 * (i as f32)).collect();
                p.copy_from(&Tensor::from_vec(vals, [len]).unwrap()).unwrap();
            }
        }
    }
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    save_omni_weights(&model_path, &model, &meta, None).unwrap();

    // Create a deterministic 6-frame sequence.
    let frames_dir = dir.join("frames");
    for i in 0..6u8 {
        write_rgb(&frames_dir.join(format!("{i:04}.png")), 32, 32, [30 + i * 15, 90 + i * 10, 180 - i * 12]);
    }

    // 1. Default (without --temporal-confidence): omits `temporal_confidence` key from `done`
    //    and matches a second identical run bit-for-bit.
    let (c_base1, mut l_base1, e_base1) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--frames", s(&frames_dir)],
        "--conf 0.25 --iou 0.7 --no-anticipate --device cpu --seed 5",
    );
    assert_eq!(c_base1, 0, "{e_base1}");
    let (c_base2, mut l_base2, e_base2) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--frames", s(&frames_dir)],
        "--conf 0.25 --iou 0.7 --no-anticipate --device cpu --seed 5",
    );
    assert_eq!(c_base2, 0, "{e_base2}");
    let done_base = l_base1.last().unwrap().clone();
    assert_match(&done_base, json!({"event": "done", "mode": "temporal", "frames": 6}));
    assert!(
        done_base.get("temporal_confidence").is_none(),
        "default omni detect must omit temporal_confidence field: {done_base}"
    );
    for (a, b) in l_base1.iter_mut().zip(&mut l_base2) {
        if a["event"] == "frame" {
            a.as_object_mut().unwrap().remove("step_ms");
            b.as_object_mut().unwrap().remove("step_ms");
            assert_eq!(a, b);
        }
    }

    // 2. With --temporal-confidence: emits `"temporal_confidence": true`, produces valid
    //    score-sorted detections filtered at `--conf`, and alters stream scores relative to raw.
    let (c_tc, l_tc, e_tc) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--frames", s(&frames_dir)],
        "--conf 0.25 --iou 0.7 --no-anticipate --temporal-confidence --device cpu --seed 5",
    );
    assert_eq!(c_tc, 0, "{e_tc}");
    let done_tc = l_tc.last().unwrap();
    assert_match(
        done_tc,
        json!({"event": "done", "mode": "temporal", "frames": 6, "temporal_confidence": true}),
    );

    let base_frames: Vec<_> = l_base1.iter().filter(|v| v["event"] == "frame").collect();
    let tc_frames: Vec<_> = l_tc.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(tc_frames.len(), 6);
    let mut any_diff = false;
    for (bf, tf) in base_frames.iter().zip(&tc_frames) {
        let dets = varr(&tf["detections"]);
        assert!(dets.windows(2).all(|w| w[0]["score"].as_f64() >= w[1]["score"].as_f64()));
        for d in dets {
            let sc = d["score"].as_f64().unwrap();
            assert!((0.25..=1.0).contains(&sc), "reported box score {sc} must satisfy --conf 0.25");
        }
        if bf["detections"] != tf["detections"] {
            any_diff = true;
        }
    }
    assert!(any_diff, "expected --temporal-confidence to alter streaming detection scores");

    // 3. Single `--image --temporal-confidence` routes cleanly through TemporalDetectEngine.
    let single_img = frames_dir.join("0000.png");
    let (c_img, l_img, e_img) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--image", s(&single_img)],
        "--conf 0.25 --iou 0.7 --no-anticipate --temporal-confidence --device cpu",
    );
    assert_eq!(c_img, 0, "{e_img}");
    assert_match(
        l_img.last().unwrap(),
        json!({"event": "done", "mode": "temporal", "source": "image", "frames": 1, "temporal_confidence": true}),
    );

    // 4. Combined `--adaptive-crops 2 --temporal-confidence` runs post-merge temporal confidence
    //    filtering in source coordinates, respects `--max-det` & `--conf`, and emits both keys.
    let hi_dir = dir.join("hi_frames");
    for i in 0..5u8 {
        write_rgb(&hi_dir.join(format!("{i:04}.png")), 96, 64, [20 + i * 20, 60 + i * 15, 170 - i * 18]);
    }
    let (c_comb, l_comb, e_comb) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--frames", s(&hi_dir)],
        "--conf 0.25 --iou 0.7 --max-det 4 --no-anticipate --adaptive-crops 2 --crop-size 32 --crop-classes 0 --temporal-confidence --device cpu --seed 5",
    );
    assert_eq!(c_comb, 0, "{e_comb}");
    let done_comb = l_comb.last().unwrap();
    assert_match(
        done_comb,
        json!({
            "event": "done",
            "mode": "temporal",
            "frames": 5,
            "temporal_confidence": true,
            "adaptive_crops_budget": 2
        }),
    );
    let comb_frames: Vec<_> = l_comb.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(comb_frames.len(), 5);
    for f in &comb_frames {
        let dets = varr(&f["detections"]);
        assert!(dets.len() <= 4, "combined mode must honor --max-det 4, got {}", dets.len());
        assert!(dets.windows(2).all(|w| w[0]["score"].as_f64() >= w[1]["score"].as_f64()));
        for d in dets {
            let sc = d["score"].as_f64().unwrap();
            assert!((0.25..=1.0).contains(&sc), "combined box score {sc} must satisfy --conf 0.25");
        }
        assert!(f.get("adaptive_crops").is_some() && f.get("crop_stats").is_some());
        assert_eq!(
            f["crop_stats"]["merged_detections"].as_u64(),
            Some(dets.len() as u64),
            "crop_stats.merged_detections must match post-TC emitted detections count"
        );
    }

    // 5. Provenance check without `--crop-classes`: `--conf` governs overview detections while
    //    `--crop-conf` governs crop detections (no leaking sub-`--conf` overview boxes when
    //    `--conf 1.0 --crop-conf 0.0`, and no dropping overview boxes when `--conf 0.25 --crop-conf 1.0`).
    let single_hi = hi_dir.join("0000.png");
    let (c_hi_conf, l_hi_conf, e_hi_conf) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--image", s(&single_hi)],
        "--conf 1.0 --crop-conf 0.0 --iou 0.7 --no-anticipate --adaptive-crops 1 --crop-size 32 --temporal-confidence --device cpu",
    );
    assert_eq!(c_hi_conf, 0, "{e_hi_conf}");
    let f_hi_conf = l_hi_conf.iter().find(|v| v["event"] == "frame").unwrap();
    let crop_rect = varr(&f_hi_conf["adaptive_crops"])[0]["rect"].as_array().unwrap();
    let (cx1, cy1, cw, ch) = (
        crop_rect[0].as_f64().unwrap(),
        crop_rect[1].as_f64().unwrap(),
        crop_rect[2].as_f64().unwrap(),
        crop_rect[3].as_f64().unwrap(),
    );
    let hi_conf_dets = varr(&f_hi_conf["detections"]);
    assert!(
        !hi_conf_dets.is_empty(),
        "expected crop detections to survive --conf 1.0 --crop-conf 0.0 inside sole crop"
    );
    assert_eq!(f_hi_conf["crop_stats"]["merged_detections"].as_u64(), Some(hi_conf_dets.len() as u64));
    for d in hi_conf_dets {
        // Every surviving box with `--conf 1.0 --crop-conf 0.0` must come from inside the sole crop.
        assert!(
            d["x1"].as_f64().unwrap() >= cx1 - 1e-3
                && d["y1"].as_f64().unwrap() >= cy1 - 1e-3
                && d["x2"].as_f64().unwrap() <= cx1 + cw + 1e-3
                && d["y2"].as_f64().unwrap() <= cy1 + ch + 1e-3,
            "overview box leaked past --conf 1.0 outside sole crop [{cx1},{cy1},{cw},{ch}]: {d}"
        );
    }

    let (c_hi_crop, l_hi_crop, e_hi_crop) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--image", s(&single_hi)],
        "--conf 0.25 --crop-conf 1.0 --iou 0.7 --no-anticipate --adaptive-crops 1 --crop-size 32 --temporal-confidence --device cpu",
    );
    assert_eq!(c_hi_crop, 0, "{e_hi_crop}");
    let f_hi_crop = l_hi_crop.iter().find(|v| v["event"] == "frame").unwrap();
    let kept_overview = varr(&f_hi_crop["detections"]);
    assert!(
        !kept_overview.is_empty(),
        "overview detections >= --conf 0.25 must not be dropped by --crop-conf 1.0"
    );
    assert_eq!(f_hi_crop["crop_stats"]["merged_detections"].as_u64(), Some(kept_overview.len() as u64));

    // 6. Standalone `--frames --temporal-confidence` (without `--adaptive-crops`) resets its
    //    confidence filter across mixed-resolution frames (64x48 -> 64x48 -> 96x64).
    let mix_dir = dir.path().join("frames_mixed");
    write_rgb(&mix_dir.join("0000.png"), 64, 48, [120, 160, 200]);
    write_rgb(&mix_dir.join("0001.png"), 64, 48, [120, 160, 200]);
    write_rgb(&mix_dir.join("0002.png"), 96, 64, [120, 160, 200]);
    let (c_mix, l_mix, e_mix) = cmd_json(
        &["omni", "detect", "--model", s(&model_path), "--frames", s(&mix_dir)],
        "--conf 0.05 --iou 0.7 --predictive-fusion off --no-anticipate --temporal-confidence --device cpu",
    );
    assert_eq!(c_mix, 0, "{e_mix}");
    let mix_frames: Vec<_> = l_mix.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(mix_frames.len(), 3);
    assert_eq!(mix_frames[0]["image"], json!([64, 48]));
    assert_eq!(mix_frames[2]["image"], json!([96, 64]));
    let scores_of = |f: &serde_json::Value| -> Vec<f64> {
        varr(&f["detections"]).iter().map(|d| d["score"].as_f64().unwrap()).collect()
    };
    let (s0, s1, s2) = (scores_of(mix_frames[0]), scores_of(mix_frames[1]), scores_of(mix_frames[2]));
    assert!(!s0.is_empty(), "expected detections on mixed-size stream");
    assert_ne!(s1, s0, "frame 1 at same resolution should reflect temporal continuity");
    assert_eq!(
        s2, s0,
        "frame 2 after 64x48 -> 96x64 resize must reset temporal confidence to frame-0 scores"
    );
    let mix_done = l_mix.iter().find(|v| v["event"] == "done").unwrap();
    assert_eq!(mix_done["temporal_confidence"], true);
}
