//! End-to-end integration tests for `folo omni detect --adaptive-crops` and companion crop flags.

use std::path::Path;

use serde_json::json;

use crate::common::{
    Cli, assert_describe_words, assert_match, assert_near, assert_omits, described_arg, events_of,
    first_event, save_custom_tiny_omni, save_tiny_latent_omni_and_vae, varr, vf, vs, vu,
};

fn write_dot_frame(path: &Path, w: u32, h: u32, dot: Option<(u32, u32)>) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        if dot.is_some_and(|(dx, dy)| x >= dx && x < dx + 8 && y >= dy && y < dy + 8) {
            image::Rgb([250, 250, 250])
        } else {
            image::Rgb([25, 35, 45])
        }
    });
    img.save(path).unwrap();
}

#[test]
fn describe_omni_detect_exposes_adaptive_crop_flags_and_bounds() {
    let detect = assert_describe_words(
        &["omni", "detect"],
        "args",
        "adaptive_crops crop_size crop_model crop_vae crop_classes crop_conf crop_track_crops overview_roi",
    );
    let chk = |n: &str, w: serde_json::Value| assert_match(described_arg(&detect, n), w);
    chk("adaptive_crops", json!({"default": "0", "bounds": {"minimum": 0, "maximum": 16}}));
    chk("crop_size", json!({"default": "480", "requires": ["--adaptive-crops"]}));
    chk("crop_model", json!({"requires": ["--adaptive-crops"]}));
    chk("crop_vae", json!({"requires": ["--adaptive-crops", "--crop-model"]}));
    chk("crop_classes", json!({"requires": ["--adaptive-crops"]}));
    chk("crop_conf", json!({"bounds": {"minimum": 0.0, "maximum": 1.0}, "requires": ["--adaptive-crops"]}));
    chk(
        "crop_track_crops",
        json!({"bounds": {"minimum": 0, "maximum": 16}, "requires": ["--adaptive-crops"]}),
    );
}

#[test]
fn adaptive_crops_zero_preserves_schema_parity_and_rejects_invalid_flags() {
    let t = Cli::new("cli-omni-adaptive-parity");
    save_custom_tiny_omni(&t.join("primary.folo"), &["player", "ball"], 2, 7);
    write_dot_frame(&t.join("frames/0000.png"), 64, 48, None);
    write_dot_frame(&t.join("frames/0001.png"), 64, 48, Some((44, 30)));

    let l0 =
        t.lines("omni detect --model @primary.folo --frames @frames --conf 0.001 --iou 0.7 --device cpu");
    let l1 = t.lines("omni detect --model @primary.folo --frames @frames --adaptive-crops 0 --conf 0.001 --iou 0.7 --device cpu");
    assert_eq!(l0.len(), l1.len());
    for (a, b) in l0.iter().zip(&l1) {
        assert_omits(
            b,
            &["adaptive_crops", "crop_stats", "adaptive_crops_budget", "total_crops", "mean_crops_per_frame"],
        );
        assert_eq!((&a["event"], &a["detections"]), (&b["event"], &b["detections"]));
    }

    for bad in [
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
        t.bad(&format!("omni detect --model @primary.folo --image @frames/0000.png {bad} --device cpu"));
    }
}

#[test]
fn adaptive_crops_single_image_streaming_and_track_integration() {
    let t = Cli::new("cli-omni-adaptive-stream");
    save_custom_tiny_omni(&t.join("primary.folo"), &["player", "ball"], 2, 13);
    write_dot_frame(&t.join("frames/0000.png"), 96, 64, None);
    write_dot_frame(&t.join("frames/0001.png"), 96, 64, Some((72, 44)));
    write_dot_frame(&t.join("frames/0002.png"), 96, 64, Some((76, 46)));

    let sl = t.lines("omni detect --model @primary.folo --image @frames/0000.png --adaptive-crops 2 --crop-size 32 --conf 0.001 --crop-conf 0.001 --device cpu");
    let sf = first_event(&sl, "frame");
    let sc = varr(&sf["adaptive_crops"]);
    assert!(!sc.is_empty() && sc.len() <= 2 && varr(&sc[0]["rect"]).len() == 4);
    assert_eq!(vu(&sf["crop_stats"]["crops_executed"]), sc.len() as u64);
    assert_match(sl.last().unwrap(), json!({"event": "done", "mode": "single", "adaptive_crops_budget": 2}));
    assert_eq!(sl.last().unwrap()["total_crops"], sc.len());

    let fl = t.lines("omni detect --model @primary.folo --frames @frames --adaptive-crops 2 --crop-size 32x32 --crop-classes ball --conf 0.001 --crop-conf 0.001 --device cpu");
    let fevs = events_of(&fl, "frame");
    assert_eq!(fevs.len(), 3);
    let mut sum_crops = 0u64;
    for ev in &fevs {
        let crops = varr(&ev["adaptive_crops"]);
        assert!(!crops.is_empty() && crops.len() <= 2);
        sum_crops += vu(&ev["crop_stats"]["crops_executed"]);
    }
    assert!(varr(&fevs[1]["adaptive_crops"]).iter().any(|c| vs(&c["origin"]) == "motion_salience"));
    let fdone = fl.last().unwrap();
    let w =
        json!({"event": "done", "mode": "temporal", "adaptive_crops_budget": 2, "total_crops": sum_crops});
    assert_match(fdone, w);
    assert_near(&fdone["mean_crops_per_frame"], sum_crops as f64 / 3.0, 1e-6);

    let tl = t.lines("omni detect --model @primary.folo --frames @frames --track --adaptive-crops 2 --crop-size 32 --conf 0.001 --device cpu");
    let tf = first_event(&tl, "frame");
    assert!(tf["tracks"].is_array() && tf["adaptive_crops"].is_array() && tf["crop_stats"].is_object());
    assert_match(tl.last().unwrap(), json!({"event": "done", "tracked": true, "adaptive_crops_budget": 2}));
}

#[test]
fn adaptive_crops_dedicated_crop_model_remapping_and_validation() {
    let t = Cli::new("cli-omni-adaptive-crop-model");
    for (file, cls, n, seed) in [
        ("primary_2cls.folo", &["player", "ball"][..], 2, 17),
        ("crop_ball_1cls.folo", &["ball"], 1, 23),
        ("crop_swapped_2cls.folo", &["ball", "player"], 2, 31),
        ("crop_wrong_1cls.folo", &["drone"], 1, 37),
        ("crop_unnamed_1cls.folo", &[], 1, 41),
        ("crop_unnamed_2cls.folo", &[], 2, 43),
    ] {
        save_custom_tiny_omni(&t.join(file), cls, n, seed);
    }
    write_dot_frame(&t.join("scene.png"), 96, 64, Some((40, 28)));
    let check_ball = |v: &serde_json::Value, non_empty: bool| {
        let dets = varr(&v["detections"]);
        assert!(!non_empty || !dets.is_empty());
        assert!(dets.iter().all(|d| d["class"] == 1 && d["name"] == "ball"), "{dets:?}");
    };
    let d1 = t.ok("omni detect --model @primary_2cls.folo --crop-model @crop_ball_1cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --conf 0.999 --crop-conf 0.001 --device cpu");
    check_ball(&d1, true);
    let d2 = t.ok("omni detect --model @primary_2cls.folo --crop-model @crop_swapped_2cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --crop-classes 1 --conf 0.999 --crop-conf 0.001 --device cpu");
    check_ball(&d2, false);

    save_tiny_latent_omni_and_vae(
        &t.join("crop_latent_ball.folo"),
        &t.join("crop_vae.folo"),
        None,
        Some(vec!["ball".into()]),
        142,
    );
    t.bads(&[
        "omni detect --model @primary_2cls.folo --crop-model @crop_wrong_1cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --device cpu",
        "omni detect --model @primary_2cls.folo --crop-model @crop_unnamed_1cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --device cpu",
        "omni detect --model @primary_2cls.folo --crop-model @crop_unnamed_2cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --device cpu",
        "omni detect --model @primary_2cls.folo --crop-model @crop_ball_1cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --crop-classes player --device cpu",
        "omni detect --model @primary_2cls.folo --crop-model @crop_latent_ball.folo --image @scene.png --adaptive-crops 1 --crop-size 128 --device cpu",
        "omni detect --model @primary_2cls.folo --crop-model @crop_ball_1cls.folo --crop-vae @crop_vae.folo --image @scene.png --adaptive-crops 1 --crop-size 32 --device cpu",
    ]);
    let dlat = t.ok("omni detect --model @primary_2cls.folo --crop-model @crop_latent_ball.folo --crop-vae @crop_vae.folo --image @scene.png --adaptive-crops 1 --crop-size 128 --conf 0.999 --crop-conf 0.001 --device cpu");
    assert_eq!(dlat["total_crops"], 1);
    check_ball(&dlat, false);
}

#[test]
fn adaptive_crops_resets_both_overview_and_proposer_on_scene_cut_and_resolution_change() {
    let t = Cli::new("cli-omni-adaptive-cut-reset");
    save_custom_tiny_omni(&t.join("primary.folo"), &["player", "ball"], 2, 53);
    std::fs::create_dir_all(t.join("frames")).unwrap();
    let write_scene = |name: &str, w: u32, h: u32, bg: [u8; 3], roi_bg: [u8; 3], dot: Option<(u32, u32)>| {
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            if dot.is_some_and(|(dx, dy)| x >= dx && x < dx + 8 && y >= dy && y < dy + 8) {
                image::Rgb([250, 20, 20])
            } else if x < 32 && y < 32 {
                image::Rgb(roi_bg)
            } else {
                image::Rgb(bg)
            }
        });
        img.save(t.join("frames").join(name)).unwrap();
    };
    for i in 0..5u32 {
        let d = (i > 0).then_some((40 + i * 8, 36));
        write_scene(&format!("{i:04}.png"), 96, 64, [15, 20, 25], [20, 20, 20], d);
    }
    write_scene("0005.png", 96, 64, [240, 240, 240], [20, 20, 20], None);
    write_scene("0006.png", 128, 80, [240, 240, 240], [20, 20, 20], None);

    let events = t.lines("omni detect --model @primary.folo --frames @frames --track --overview-roi 0,0,32,32 --adaptive-crops 2 --crop-size 32 --crop-classes ball --conf 0.001 --crop-conf 0.001 --max-det 2 --device cpu");
    let fevs = events_of(&events, "frame");
    assert!(fevs.len() == 7 && fevs[0]["clip_index"] == 0 && fevs[1]["used_prior"] == true);
    assert!(fevs[4]["used_prior"] == true && fevs[4]["clip_index"] == 0);
    for (idx, clip) in [(5, 1), (6, 2)] {
        assert_match(fevs[idx], json!({"used_prior": false, "clip_index": clip}));
        assert!(varr(&fevs[idx]["adaptive_crops"]).iter().all(|c| vs(&c["origin"]) == "sweep_fallback"));
    }
    let seen: std::collections::BTreeSet<u64> =
        fevs.iter().filter(|f| !varr(&f["tracks"]).is_empty()).map(|f| vu(&f["clip_index"])).collect();
    assert!(seen.len() == 3 && vu(&events.last().unwrap()["unique_tracks"]) >= 3);
}

#[test]
fn omni_detect_overview_roi_and_crop_track_crops_controls() {
    let t = Cli::new("omni_adaptive_roi");
    save_custom_tiny_omni(&t.join("model.folo"), &["player", "ball"], 2, 13);
    for i in 0..3u32 {
        write_dot_frame(&t.join(format!("frames/frame_{i:03}.png")), 96, 64, Some((64 + i * 6, 8)));
    }

    let events = t.lines("omni detect --model @model.folo --frames @frames --overview-roi 8,16,56,56 --adaptive-crops 2 --crop-size 32 --crop-track-crops 0 --conf 0.001 --device cpu");
    let frames = events_of(&events, "frame");
    assert_eq!(frames.len(), 3);
    for f in &frames {
        assert!(f["image"] == json!([96, 64]) && f["crop_stats"]["track_crops"] == 0);
        for c in varr(&f["adaptive_crops"]) {
            let r = varr(&c["rect"]);
            assert!(vu(&r[0]) + vu(&r[2]) <= 96 && vu(&r[1]) + vu(&r[3]) <= 64);
        }
        for d in varr(&f["detections"]) {
            assert!(
                vf(&d["x1"]) >= 0.0 && vf(&d["x2"]) <= 96.0 && vf(&d["y1"]) >= 0.0 && vf(&d["y2"]) <= 64.0
            );
        }
    }

    let single = t.ok("omni detect --model @model.folo --image @frames/frame_000.png --overview-roi 16,16,64,48 --conf 0.001 --device cpu");
    for d in varr(&single["detections"]) {
        assert!(vf(&d["x1"]) >= 16.0 - 1e-3 && vf(&d["x2"]) <= 64.0 + 1e-3);
        assert!(vf(&d["y1"]) >= 16.0 - 1e-3 && vf(&d["y2"]) <= 48.0 + 1e-3);
    }

    t.bads(&[
        "omni detect --model @model.folo --image @frames/frame_000.png --overview-roi 0,0,200,64 --device cpu",
        "omni detect --model @model.folo --image @frames/frame_000.png --overview-roi 32,16,16,48 --device cpu",
        "omni detect --model @model.folo --image @frames/frame_000.png --overview-roi 1,2,3 --device cpu",
        "omni detect --model @model.folo --image @frames/frame_000.png --crop-track-crops 1 --device cpu",
        "omni detect --model @model.folo --image @frames/frame_000.png --adaptive-crops 2 --crop-track-crops 3 --device cpu",
    ]);
}
