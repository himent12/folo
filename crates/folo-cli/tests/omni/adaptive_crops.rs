//! End-to-end integration tests for `folo omni detect --adaptive-crops` and companion crop flags.

use std::path::Path;

use folo_core::rng::Rng;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights, vae_fingerprint,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig, WorldVae, WorldVaeConfig, WorldVaeMeta, save_world_vae};
use serde_json::json;

use crate::common::{
    assert_describe_has, assert_match, cmd_err, cmd_json, cmd_ok, edit_folo_meta, s, varr, vs,
};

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
            "crop_vae",
            "crop_classes",
            "crop_conf",
            "crop_track_crops",
            "overview_roi",
        ],
    );
    let arg = |name: &str| varr(&detect["args"]).iter().find(|a| vs(&a["name"]) == name).unwrap().clone();
    assert_match(&arg("adaptive_crops"), json!({"default": "0", "bounds": {"minimum": 0, "maximum": 16}}));
    assert_match(&arg("crop_size"), json!({"default": "480", "requires": ["--adaptive-crops"]}));
    assert_match(&arg("crop_model"), json!({"requires": ["--adaptive-crops"]}));
    assert_match(&arg("crop_vae"), json!({"requires": ["--adaptive-crops", "--crop-model"]}));
    assert_match(&arg("crop_classes"), json!({"requires": ["--adaptive-crops"]}));
    assert_match(
        &arg("crop_conf"),
        json!({"bounds": {"minimum": 0.0, "maximum": 1.0}, "requires": ["--adaptive-crops"]}),
    );
    assert_match(
        &arg("crop_track_crops"),
        json!({"bounds": {"minimum": 0, "maximum": 16}, "requires": ["--adaptive-crops"]}),
    );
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
        "--crop-vae vae.folo",
        "--crop-classes ball",
        "--crop-conf 0.2",
        "--adaptive-crops 2 --crop-vae vae.folo",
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
    let unnamed_2cls = dir.join("crop_unnamed_2cls.folo");

    save_custom_tiny_omni(&primary, vec!["player", "ball"], 2, 17);
    save_custom_tiny_omni(&ball_only, vec!["ball"], 1, 23);
    save_custom_tiny_omni(&swapped, vec!["ball", "player"], 2, 31);
    save_custom_tiny_omni(&mismatched, vec!["drone"], 1, 37);
    save_custom_tiny_omni(&unnamed_1cls, vec![], 1, 41);
    save_custom_tiny_omni(&unnamed_2cls, vec![], 2, 43);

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

    // Unknown class name or unnamed crop models (even equal-count!) must fail with `invalid_config`.
    for bad_crop in [&mismatched, &unnamed_1cls, &unnamed_2cls] {
        cmd_err(
            &["omni", "detect", "--model", s(&primary), "--crop-model", s(bad_crop), "--image", s(&img)],
            "--adaptive-crops 2 --crop-size 32 --device cpu",
            2,
            "invalid_config",
        );
    }

    // Disjoint `--crop-classes` vs `--crop-model` classes must fail with `invalid_config`.
    cmd_err(
        &["omni", "detect", "--model", s(&primary), "--crop-model", s(&ball_only), "--image", s(&img)],
        "--adaptive-crops 2 --crop-size 32 --crop-classes player --device cpu",
        2,
        "invalid_config",
    );

    // Pixel overview + latent `--crop-model`: rejected without `--crop-vae`, succeeds with `--crop-vae`,
    // and pixel `--crop-model` rejects `--crop-vae`.
    let latent_crop = dir.join("crop_latent_ball.folo");
    let crop_vae = dir.join("crop_vae.folo");
    {
        let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5);
        let vae = WorldVae::new(vae_cfg.clone(), &mut Rng::seed(141)).unwrap();
        save_world_vae(&crop_vae, &vae, &WorldVaeMeta::new(vae_cfg).unwrap(), None).unwrap();
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [128, 128],
            1,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_latent(4, 4)
        .with_class_names(vec!["ball".to_string()]);
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(142)).unwrap();
        let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, None).unwrap();
        save_omni_weights(&latent_crop, &model, &meta, None).unwrap();
        let fp = vae_fingerprint(&vae).unwrap();
        edit_folo_meta(&latent_crop, |m| {
            m.insert("folo.omni.vae_latent_scale".into(), json!("0.5"));
            m.insert("folo.omni.vae_fingerprint".into(), json!(fp.to_string()));
        });
    }
    cmd_err(
        &["omni", "detect", "--model", s(&primary), "--crop-model", s(&latent_crop), "--image", s(&img)],
        "--adaptive-crops 1 --crop-size 128 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &[
            "omni",
            "detect",
            "--model",
            s(&primary),
            "--crop-model",
            s(&ball_only),
            "--crop-vae",
            s(&crop_vae),
            "--image",
            s(&img),
        ],
        "--adaptive-crops 1 --crop-size 32 --device cpu",
        2,
        "invalid_config",
    );
    let done_lat = cmd_ok(
        &[
            "omni",
            "detect",
            "--model",
            s(&primary),
            "--crop-model",
            s(&latent_crop),
            "--crop-vae",
            s(&crop_vae),
            "--image",
            s(&img),
        ],
        "--adaptive-crops 1 --crop-size 128 --conf 0.999 --crop-conf 0.001 --device cpu",
    );
    assert_eq!(done_lat["total_crops"].as_u64().unwrap(), 1);
    for d in varr(&done_lat["detections"]) {
        assert_eq!(d["class"].as_u64().unwrap(), 1);
        assert_eq!(vs(&d["name"]), "ball");
    }
}

#[test]
fn adaptive_crops_resets_both_overview_and_proposer_on_scene_cut_and_resolution_change() {
    let dir = TestDir::new("cli-omni-adaptive-cut-reset");
    let model = dir.join("primary.folo");
    save_custom_tiny_omni(&model, vec!["player", "ball"], 2, 53);

    let frames = dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    let write_scene = |name: &str, w: u32, h: u32, bg: [u8; 3], roi_bg: [u8; 3], dot: Option<(u32, u32)>| {
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            if let Some((dx, dy)) = dot
                && x >= dx
                && x < dx + 8
                && y >= dy
                && y < dy + 8
            {
                return image::Rgb([250, 20, 20]);
            }
            if x < 32 && y < 32 { image::Rgb(roi_bg) } else { image::Rgb(bg) }
        });
        img.save(frames.join(name)).unwrap();
    };

    // Frames 0..=4: dark shot (5 frames >= min_shot_len 4) with a moving red dot on frames 1..=4.
    // Top-left 32x32 overview ROI stays constant [20, 20, 20] across the cut at frame 5 so only
    // full-frame source cut detection can catch the cut!
    for i in 0..5u32 {
        let dot = (i > 0).then_some((40 + i * 8, 36));
        write_scene(&format!("{i:04}.png"), 96, 64, [15, 20, 25], [20, 20, 20], dot);
    }
    // Frame 5: same-resolution hard cut outside the overview ROI (bright white background).
    write_scene("0005.png", 96, 64, [240, 240, 240], [20, 20, 20], None);
    // Frame 6: source resolution change (96x64 -> 128x80).
    write_scene("0006.png", 128, 80, [240, 240, 240], [20, 20, 20], None);

    let (code, events, err) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames)],
        "--track --overview-roi 0,0,32,32 --adaptive-crops 2 --crop-size 32 --crop-classes ball --conf 0.001 --crop-conf 0.001 --max-det 2 --device cpu",
    );
    assert_eq!(code, 0, "{err}");
    let fevs: Vec<&serde_json::Value> = events.iter().filter(|e| e["event"] == "frame").collect();
    assert_eq!(fevs.len(), 7);
    assert_eq!(fevs[0]["clip_index"], json!(0));
    assert_eq!(fevs[1]["used_prior"], json!(true));
    assert_eq!(fevs[4]["used_prior"], json!(true));
    assert_eq!(fevs[4]["clip_index"], json!(0));

    // Frame 5 (hard cut outside overview ROI) must reset BOTH overview (`used_prior: false`) and
    // adaptive proposer (no stale motion_salience or track_prior from frame 4 -> sweep_fallback only),
    // AND advance `clip_index` (`0 -> 1`) so restarted ByteTrack IDs do not collide with shot 0.
    assert_eq!(fevs[5]["used_prior"], json!(false), "hard cut must reset overview engine: {}", fevs[5]);
    assert_eq!(fevs[5]["clip_index"], json!(1), "hard cut must advance clip_index: {}", fevs[5]);
    assert!(
        varr(&fevs[5]["adaptive_crops"]).iter().all(|c| vs(&c["origin"]) == "sweep_fallback"),
        "hard cut must reset adaptive proposer baseline and hints: {}",
        fevs[5]["adaptive_crops"]
    );

    // Frame 6 (source resolution change) must also reset BOTH overview and adaptive proposer and
    // advance `clip_index` (`1 -> 2`).
    assert_eq!(fevs[6]["used_prior"], json!(false), "source resize must reset overview engine: {}", fevs[6]);
    assert_eq!(fevs[6]["clip_index"], json!(2), "source resize must advance clip_index: {}", fevs[6]);
    assert!(
        varr(&fevs[6]["adaptive_crops"]).iter().all(|c| vs(&c["origin"]) == "sweep_fallback"),
        "source resize must reset adaptive proposer baseline and hints: {}",
        fevs[6]["adaptive_crops"]
    );

    // Verify `unique_tracks` does not collapse restarted track_id=1 across automatic resets.
    let done = events.last().unwrap();
    let seen_clips_with_tracks: std::collections::BTreeSet<u64> = fevs
        .iter()
        .filter(|f| !varr(&f["tracks"]).is_empty())
        .map(|f| f["clip_index"].as_u64().unwrap())
        .collect();
    assert!(
        seen_clips_with_tracks.len() == 3,
        "expected active tracks across all 3 clip segments (0, 1, 2), got {seen_clips_with_tracks:?}"
    );
    assert!(
        done["unique_tracks"].as_u64().unwrap() >= 3,
        "expected unique_tracks >= 3 across 3 automatic-reset segments, got {done}"
    );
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
