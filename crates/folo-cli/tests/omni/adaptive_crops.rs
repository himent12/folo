//! End-to-end integration tests for `folo omni detect --adaptive-crops` and companion crop flags.

use std::path::Path;

use serde_json::json;

use crate::common::{
    Cli, assert_match, assert_near, assert_omits, events_of, first_event, save_custom_tiny_omni,
    save_tiny_latent_omni_and_vae, varr, vf, vs, vu,
};

fn write_dot_frame(path: &Path, w: u32, h: u32, dot: Option<(u32, u32)>) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    image::RgbImage::from_fn(w, h, |x, y| {
        if dot.is_some_and(|(dx, dy)| x >= dx && x < dx + 8 && y >= dy && y < dy + 8) {
            image::Rgb([250, 250, 250])
        } else {
            image::Rgb([25, 35, 45])
        }
    })
    .save(path)
    .unwrap();
}

#[test]
fn adaptive_crops_parity_streaming_roi_and_guards() {
    let t = Cli::new("cli-omni-adaptive-e2e");
    save_custom_tiny_omni(&t.join("primary.folo"), &["player", "ball"], 2, 13);
    write_dot_frame(&t.join("frames/0000.png"), 96, 64, None);
    write_dot_frame(&t.join("frames/0001.png"), 96, 64, Some((72, 44)));
    write_dot_frame(&t.join("frames/0002.png"), 96, 64, Some((76, 46)));

    // 1. `--adaptive-crops 0` preserves exact schema parity.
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

    // 2. Single-image, streaming motion salience, and `--track` integration.
    let sl = t.lines("omni detect --model @primary.folo --image @frames/0000.png --adaptive-crops 2 --crop-size 32 --conf 0.001 --crop-conf 0.001 --device cpu");
    let sc = varr(&first_event(&sl, "frame")["adaptive_crops"]);
    assert!(!sc.is_empty() && sc.len() <= 2 && varr(&sc[0]["rect"]).len() == 4);
    assert_match(
        sl.last().unwrap(),
        json!({"event": "done", "mode": "single", "adaptive_crops_budget": 2, "total_crops": sc.len()}),
    );

    let fl = t.lines("omni detect --model @primary.folo --frames @frames --adaptive-crops 2 --crop-size 32x32 --crop-classes ball --conf 0.001 --crop-conf 0.001 --device cpu");
    let fevs = events_of(&fl, "frame");
    let sum_crops: u64 = fevs.iter().map(|e| vu(&e["crop_stats"]["crops_executed"])).sum();
    assert!(
        fevs.len() == 3
            && varr(&fevs[1]["adaptive_crops"]).iter().any(|c| vs(&c["origin"]) == "motion_salience")
    );
    assert_match(
        fl.last().unwrap(),
        json!({"event": "done", "mode": "temporal", "adaptive_crops_budget": 2, "total_crops": sum_crops}),
    );
    assert_near(&fl.last().unwrap()["mean_crops_per_frame"], sum_crops as f64 / 3.0, 1e-6);

    let tl = t.lines("omni detect --model @primary.folo --frames @frames --track --adaptive-crops 2 --crop-size 32 --conf 0.001 --device cpu");
    let tf = first_event(&tl, "frame");
    assert!(tf["tracks"].is_array() && tf["adaptive_crops"].is_array() && tf["crop_stats"].is_object());
    assert_match(tl.last().unwrap(), json!({"event": "done", "tracked": true, "adaptive_crops_budget": 2}));

    // 3. `--overview-roi` and `--crop-track-crops` controls.
    let roi_evs = t.lines("omni detect --model @primary.folo --frames @frames --overview-roi 8,16,56,56 --adaptive-crops 2 --crop-size 32 --crop-track-crops 0 --conf 0.001 --device cpu");
    for f in events_of(&roi_evs, "frame") {
        assert!(f["image"] == json!([96, 64]) && f["crop_stats"]["track_crops"] == 0);
        assert!(varr(&f["adaptive_crops"]).iter().all(|c| {
            let r = varr(&c["rect"]);
            vu(&r[0]) + vu(&r[2]) <= 96 && vu(&r[1]) + vu(&r[3]) <= 64
        }));
    }
    let single_roi = t.ok("omni detect --model @primary.folo --image @frames/0001.png --overview-roi 16,16,64,48 --conf 0.001 --device cpu");
    assert!(varr(&single_roi["detections"]).iter().all(|d| vf(&d["x1"]) >= 16.0 - 1e-3
        && vf(&d["x2"]) <= 64.0 + 1e-3
        && vf(&d["y1"]) >= 16.0 - 1e-3
        && vf(&d["y2"]) <= 48.0 + 1e-3));

    // 4. Invalid crop/ROI flags.
    t.sub("omni detect --model @primary.folo --image @frames/0000.png").suffix("--device cpu").bads(&[
        "--crop-size 64",
        "--adaptive-crops 17",
        "--adaptive-crops 2 --crop-classes nonexistent",
        "--overview-roi 0,0,200,64",
    ]);
}

#[test]
fn adaptive_crops_dedicated_model_and_scene_cut_resets() {
    let t = Cli::new("cli-omni-adaptive-crop-model");
    for (file, cls, n, seed) in [
        ("primary_2cls.folo", &["player", "ball"][..], 2, 17),
        ("crop_ball_1cls.folo", &["ball"], 1, 23),
        ("crop_swapped_2cls.folo", &["ball", "player"], 2, 31),
        ("crop_wrong_1cls.folo", &["drone"], 1, 37),
    ] {
        save_custom_tiny_omni(&t.join(file), cls, n, seed);
    }
    save_tiny_latent_omni_and_vae(
        &t.join("crop_latent_ball.folo"),
        &t.join("crop_vae.folo"),
        None,
        Some(vec!["ball".into()]),
        142,
    );
    write_dot_frame(&t.join("scene.png"), 96, 64, Some((40, 28)));

    let check_ball = |v: &serde_json::Value, non_empty: bool| {
        let dets = varr(&v["detections"]);
        assert!(
            (!non_empty || !dets.is_empty()) && dets.iter().all(|d| d["class"] == 1 && d["name"] == "ball")
        );
    };
    check_ball(&t.ok("omni detect --model @primary_2cls.folo --crop-model @crop_ball_1cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --conf 0.999 --crop-conf 0.001 --device cpu"), true);
    check_ball(&t.ok("omni detect --model @primary_2cls.folo --crop-model @crop_swapped_2cls.folo --image @scene.png --adaptive-crops 2 --crop-size 32 --crop-classes 1 --conf 0.999 --crop-conf 0.001 --device cpu"), false);
    let dlat = t.ok("omni detect --model @primary_2cls.folo --crop-model @crop_latent_ball.folo --crop-vae @crop_vae.folo --image @scene.png --adaptive-crops 1 --crop-size 128 --conf 0.999 --crop-conf 0.001 --device cpu");
    assert_eq!(dlat["total_crops"], 1);
    check_ball(&dlat, false);

    t.sub("omni detect --model @primary_2cls.folo --image @scene.png --device cpu").bads(&[
        "--crop-model @crop_wrong_1cls.folo --adaptive-crops 2 --crop-size 32",
        "--crop-model @crop_latent_ball.folo --adaptive-crops 1 --crop-size 128",
    ]);

    // Scene cut and resolution change reset both overview prior and crop proposer.
    std::fs::create_dir_all(t.join("cut_frames")).unwrap();
    let write_scene = |name: &str, w: u32, h: u32, bg: [u8; 3], dot: Option<(u32, u32)>| {
        image::RgbImage::from_fn(w, h, |x, y| {
            if dot.is_some_and(|(dx, dy)| x >= dx && x < dx + 8 && y >= dy && y < dy + 8) {
                image::Rgb([250, 20, 20])
            } else if x < 32 && y < 32 {
                image::Rgb([20, 20, 20])
            } else {
                image::Rgb(bg)
            }
        })
        .save(t.join("cut_frames").join(name))
        .unwrap();
    };
    for i in 0..5u32 {
        write_scene(&format!("{i:04}.png"), 96, 64, [15, 20, 25], (i > 0).then_some((40 + i * 8, 36)));
    }
    write_scene("0005.png", 96, 64, [240, 240, 240], None);
    write_scene("0006.png", 128, 80, [240, 240, 240], None);

    let evs = t.lines("omni detect --model @primary_2cls.folo --frames @cut_frames --track --overview-roi 0,0,32,32 --adaptive-crops 2 --crop-size 32 --crop-classes ball --conf 0.001 --crop-conf 0.001 --max-det 2 --device cpu");
    let fevs = events_of(&evs, "frame");
    assert!(
        fevs.len() == 7
            && fevs[0]["clip_index"] == 0
            && fevs[1]["used_prior"] == true
            && fevs[4]["used_prior"] == true
    );
    for (idx, clip) in [(5, 1), (6, 2)] {
        assert_match(fevs[idx], json!({"used_prior": false, "clip_index": clip}));
        assert!(varr(&fevs[idx]["adaptive_crops"]).iter().all(|c| vs(&c["origin"]) == "sweep_fallback"));
    }
    let seen: std::collections::BTreeSet<u64> =
        fevs.iter().filter(|f| !varr(&f["tracks"]).is_empty()).map(|f| vu(&f["clip_index"])).collect();
    assert!(seen.len() == 3 && vu(&evs.last().unwrap()["unique_tracks"]) >= 3);
}
