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
}
