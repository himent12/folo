//! End-to-end integration tests for `folo omni detect --adaptive-crops` and companion crop flags.

use std::path::Path;

use folo_core::rng::Rng;
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig};
use serde_json::json;

use crate::common::{assert_describe_has, assert_match, cmd_err, cmd_json, cmd_ok, s, varr, vs};

fn save_custom_tiny_omni(path: &Path, class_names: Vec<&str>, num_classes: usize, seed: u64) {
    let mut cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        num_classes,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    if !class_names.is_empty() {
        cfg = cfg.with_class_names(class_names.into_iter().map(String::from).collect());
    }
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, None).unwrap();
    save_omni_weights(path, &model, &meta, None).unwrap();
}

fn write_dot_frame(path: &Path, w: u32, h: u32, dot: Option<(u32, u32)>) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        if let Some((dx, dy)) = dot
            && x >= dx
            && x < dx + 8
            && y >= dy
            && y < dy + 8
        {
            return image::Rgb([250, 250, 250]);
        }
        image::Rgb([25, 35, 45])
    });
    img.save(path).unwrap();
}

#[test]
fn describe_omni_detect_exposes_adaptive_crop_flags_and_bounds() {
    let detect = assert_describe_has(
        &["omni", "detect"],
        "args",
        &[
            "adaptive_crops",
            "crop_size",
            "crop_model",
            "crop_classes",
            "crop_conf",
            "crop_track_crops",
            "overview_roi",
        ],
    );
    let arg = |name: &str| varr(&detect["args"]).iter().find(|a| vs(&a["name"]) == name).unwrap().clone();
    assert_match(&arg("adaptive_crops"), json!({"default": "0", "bounds": {"minimum": 0, "maximum": 16}}));
    assert_match(&arg("crop_size"), json!({"default": "480"}));
    assert_match(&arg("crop_conf"), json!({"bounds": {"minimum": 0.0, "maximum": 1.0}}));
    assert_match(&arg("crop_track_crops"), json!({"bounds": {"minimum": 0, "maximum": 16}}));
}

#[test]
fn adaptive_crops_zero_preserves_schema_parity_and_rejects_invalid_flags() {
    let dir = TestDir::new("cli-omni-adaptive-parity");
    let model = dir.join("primary.folo");
    save_custom_tiny_omni(&model, vec!["player", "ball"], 2, 7);

    let frames = dir.join("frames");
    write_dot_frame(&frames.join("0000.png"), 64, 48, None);
    write_dot_frame(&frames.join("0001.png"), 64, 48, Some((44, 30)));

    // Schema parity: default and explicit `--adaptive-crops 0` omit all adaptive-crop fields and match.
    let (c0, l0, e0) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames)],
        "--conf 0.001 --iou 0.7 --device cpu",
    );
    let (c1, l1, e1) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames)],
        "--adaptive-crops 0 --conf 0.001 --iou 0.7 --device cpu",
    );
    assert!(c0 == 0 && c1 == 0, "{e0}\n{e1}");
    assert_eq!(l0.len(), l1.len());
    for (a, b) in l0.iter().zip(&l1) {
        let obj = b.as_object().unwrap();
        for forbidden in
            ["adaptive_crops", "crop_stats", "adaptive_crops_budget", "total_crops", "mean_crops_per_frame"]
        {
            assert!(!obj.contains_key(forbidden), "unexpected key `{forbidden}` when --adaptive-crops 0");
        }
        assert_eq!(a["event"], b["event"]);
        assert_eq!(a["detections"], b["detections"]);
    }

    // Companion flags rejected with `invalid_config` when `--adaptive-crops` is omitted or 0.
    let img = frames.join("0000.png");
    let base = ["omni", "detect", "--model", s(&model), "--image", s(&img)];
    for bad_flags in [
        "--crop-size 64",
        "--adaptive-crops 0 --crop-size 64",
        "--crop-model other.folo",
        "--crop-classes ball",
        "--crop-conf 0.2",
        "--adaptive-crops 17",
        "--adaptive-crops 2 --crop-size 15",
        "--adaptive-crops 2 --crop-size 4097",
        "--adaptive-crops 2 --crop-size 32x12",
        "--adaptive-crops 2 --crop-size bogus",
        "--adaptive-crops 2 --crop-conf 1.2",
        "--adaptive-crops 2 --crop-classes \"\"",
        "--adaptive-crops 2 --crop-classes nonexistent",
        "--adaptive-crops 2 --crop-classes 2",
    ] {
        cmd_err(&base, &format!("{bad_flags} --device cpu"), 2, "invalid_config");
    }
}

#[test]
fn adaptive_crops_single_image_streaming_and_track_integration() {
    let dir = TestDir::new("cli-omni-adaptive-stream");
    let model = dir.join("primary.folo");
    save_custom_tiny_omni(&model, vec!["player", "ball"], 2, 13);

    let frames = dir.join("frames");
    write_dot_frame(&frames.join("0000.png"), 96, 64, None);
    write_dot_frame(&frames.join("0001.png"), 96, 64, Some((72, 44)));
    write_dot_frame(&frames.join("0002.png"), 96, 64, Some((76, 46)));

    // Single-image mode supports `--adaptive-crops`.
    let (sc, sl, se) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--image", s(&frames.join("0000.png"))],
        "--adaptive-crops 2 --crop-size 32 --conf 0.001 --crop-conf 0.001 --device cpu",
    );
    assert_eq!(sc, 0, "{se}");
    let sf = sl.iter().find(|v| v["event"] == "frame").unwrap();
    let scrops = varr(&sf["adaptive_crops"]);
    assert!(!scrops.is_empty() && scrops.len() <= 2);
    assert_eq!(varr(&scrops[0]["rect"]).len(), 4);
    assert!(sf["crop_stats"]["crops_executed"].as_u64().unwrap() == scrops.len() as u64);
    let sdone = sl.last().unwrap();
    assert_match(sdone, json!({"event": "done", "mode": "single", "adaptive_crops_budget": 2}));
    assert_eq!(sdone["total_crops"].as_u64().unwrap(), scrops.len() as u64);

    // Streaming `--frames` mode with `--crop-classes ball` + `--crop-size 32x32`.
    let (fc, fl, fe) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames)],
        "--adaptive-crops 2 --crop-size 32x32 --crop-classes ball --conf 0.001 --crop-conf 0.001 --device cpu",
    );
    assert_eq!(fc, 0, "{fe}");
    let fevs: Vec<_> = fl.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(fevs.len(), 3);
    let mut sum_crops = 0u64;
    for ev in &fevs {
        let crops = varr(&ev["adaptive_crops"]);
        assert!(!crops.is_empty() && crops.len() <= 2);
        sum_crops += ev["crop_stats"]["crops_executed"].as_u64().unwrap();
    }
    assert!(
        varr(&fevs[1]["adaptive_crops"]).iter().any(|c| vs(&c["origin"]) == "motion_salience"),
        "frame 1 moving dot should trigger a motion_salience crop: {}",
        fevs[1]["adaptive_crops"]
    );
    let fdone = fl.last().unwrap();
    assert_match(fdone, json!({"event": "done", "mode": "temporal", "adaptive_crops_budget": 2}));
    assert_eq!(fdone["total_crops"].as_u64().unwrap(), sum_crops);
    assert!((fdone["mean_crops_per_frame"].as_f64().unwrap() - (sum_crops as f64 / 3.0)).abs() < 1e-6);

    // Combining `--track` and `--adaptive-crops` emits both tracks and adaptive crop metadata.
    let (tc, tl, te) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames)],
        "--track --adaptive-crops 2 --crop-size 32 --conf 0.001 --device cpu",
    );
    assert_eq!(tc, 0, "{te}");
    let tf = tl.iter().find(|v| v["event"] == "frame").unwrap();
    assert!(tf["tracks"].is_array() && tf["adaptive_crops"].is_array() && tf["crop_stats"].is_object());
    let tdone = tl.last().unwrap();
    assert_match(tdone, json!({"event": "done", "tracked": true, "adaptive_crops_budget": 2}));
}

#[test]
fn adaptive_crops_dedicated_crop_model_remapping_and_validation() {
    let dir = TestDir::new("cli-omni-adaptive-crop-model");
    let primary = dir.join("primary_2cls.folo");
    let ball_only = dir.join("crop_ball_1cls.folo");
    let swapped = dir.join("crop_swapped_2cls.folo");
    let mismatched = dir.join("crop_wrong_1cls.folo");
    let unnamed_1cls = dir.join("crop_unnamed_1cls.folo");

    save_custom_tiny_omni(&primary, vec!["player", "ball"], 2, 17);
    save_custom_tiny_omni(&ball_only, vec!["ball"], 1, 23);
    save_custom_tiny_omni(&swapped, vec!["ball", "player"], 2, 31);
    save_custom_tiny_omni(&mismatched, vec!["drone"], 1, 37);
    save_custom_tiny_omni(&unnamed_1cls, vec![], 1, 41);

    let img = dir.join("scene.png");
    write_dot_frame(&img, 96, 64, Some((40, 28)));

    // 1-class ["ball"] crop model remaps detections to primary class 1 ("ball").
    // High primary --conf 0.999 suppresses full-frame boxes so all emitted boxes come from crops.
    let done_sub = cmd_ok(
        &["omni", "detect", "--model", s(&primary), "--crop-model", s(&ball_only), "--image", s(&img)],
        "--adaptive-crops 2 --crop-size 32 --conf 0.999 --crop-conf 0.001 --device cpu",
    );
    let dets = varr(&done_sub["detections"]);
    assert!(!dets.is_empty(), "expected remapped detections from 1-class ball crop model");
    for d in dets {
        assert_eq!(d["class"].as_u64().unwrap(), 1, "crop class 0 must remap to primary class 1: {d}");
        assert_eq!(vs(&d["name"]), "ball");
    }

    // Reordered 2-class ["ball", "player"] crop model also remaps cleanly by exact class name.
    let done_swap = cmd_ok(
        &["omni", "detect", "--model", s(&primary), "--crop-model", s(&swapped), "--image", s(&img)],
        "--adaptive-crops 2 --crop-size 32 --crop-classes 1 --conf 0.999 --crop-conf 0.001 --device cpu",
    );
    for d in varr(&done_swap["detections"]) {
        assert_eq!(d["class"].as_u64().unwrap(), 1);
        assert_eq!(vs(&d["name"]), "ball");
    }

    // Unknown class name or unnamed count mismatch must fail with `invalid_config`.
    for bad_crop in [&mismatched, &unnamed_1cls] {
        cmd_err(
            &["omni", "detect", "--model", s(&primary), "--crop-model", s(bad_crop), "--image", s(&img)],
            "--adaptive-crops 2 --crop-size 32 --device cpu",
            2,
            "invalid_config",
        );
    }
}

#[test]
fn omni_detect_overview_roi_and_crop_track_crops_controls() {
    let dir = TestDir::new("omni_adaptive_roi");
    let model = dir.join("model.folo");
    save_custom_tiny_omni(&model, vec!["player", "ball"], 2, 13);
    let frames_dir = dir.join("frames");
    for i in 0..3u32 {
        write_dot_frame(&frames_dir.join(format!("frame_{i:03}.png")), 96, 64, Some((64 + i * 6, 8)));
    }

    // Decoupled `--overview-roi` reprojects primary detections into full 96x64 source coords while
    // `--adaptive-crops 2 --crop-track-crops 0` searches the full 96x64 frame with zero track priors.
    let (code, events, err) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--overview-roi 8,16,56,56 --adaptive-crops 2 --crop-size 32 --crop-track-crops 0 --conf 0.001 --device cpu",
    );
    assert_eq!(code, 0, "{err}");
    let frames: Vec<&serde_json::Value> = events.iter().filter(|e| e["event"] == "frame").collect();
    assert_eq!(frames.len(), 3);
    for f in &frames {
        assert_eq!(f["image"], json!([96, 64]));
        assert_eq!(f["crop_stats"]["track_crops"].as_u64().unwrap(), 0);
        for c in varr(&f["adaptive_crops"]) {
            let r = varr(&c["rect"]);
            assert!(r[0].as_u64().unwrap() + r[2].as_u64().unwrap() <= 96);
            assert!(r[1].as_u64().unwrap() + r[3].as_u64().unwrap() <= 64);
        }
        for d in varr(&f["detections"]) {
            assert!(d["x1"].as_f64().unwrap() >= 0.0 && d["x2"].as_f64().unwrap() <= 96.0);
            assert!(d["y1"].as_f64().unwrap() >= 0.0 && d["y2"].as_f64().unwrap() <= 64.0);
        }
    }

    // Overview-ROI without adaptive crops constrains emitted detections to the ROI bounds in source coords.
    let single_img = frames_dir.join("frame_000.png");
    let done_roi = cmd_ok(
        &["omni", "detect", "--model", s(&model), "--image", s(&single_img)],
        "--overview-roi 16,16,64,48 --conf 0.001 --device cpu",
    );
    for d in varr(&done_roi["detections"]) {
        assert!(d["x1"].as_f64().unwrap() >= 16.0 - 1e-3 && d["x2"].as_f64().unwrap() <= 64.0 + 1e-3);
        assert!(d["y1"].as_f64().unwrap() >= 16.0 - 1e-3 && d["y2"].as_f64().unwrap() <= 48.0 + 1e-3);
    }

    // Validation guards: out-of-bounds ROI, malformed ROI, track-crops > budget, track-crops without budget.
    for extra in [
        "--overview-roi 0,0,200,64 --device cpu",
        "--overview-roi 32,16,16,48 --device cpu",
        "--overview-roi 1,2,3 --device cpu",
        "--crop-track-crops 1 --device cpu",
        "--adaptive-crops 2 --crop-track-crops 3 --device cpu",
    ] {
        cmd_err(
            &["omni", "detect", "--model", s(&model), "--image", s(&single_img)],
            extra,
            2,
            "invalid_config",
        );
    }
}
