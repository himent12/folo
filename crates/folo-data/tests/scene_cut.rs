mod common;

use common::world::{
    discrete_episode, discrete_world_ds, write_discrete_world_manifest, write_loose_ep,
    write_packed_train_world,
};
use folo_data::Image;
use folo_data::check::Severity;
use folo_data::world::{
    FrameCodec, SceneCut, SceneCutConfig, SceneCutDetector, ShotSpan, WorldCheckKind, WorldCheckOptions,
    WorldSplits, WorldStorage, check_world, detect_dataset_scene_cuts, detect_scene_cuts, frame_hist_delta,
    frame_l1_delta, open_world, split_into_shots,
};
use folo_test_support::TestDir;

fn venue_cool(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    let mut img = Image::new(w, h, [20, 40, 80]);
    img.fill_rect(0, (h / 2) as i64, w as i64, h as i64, [30, 75, 110]);
    img.fill_rect(cx, cy, cx + 6, cy + 6, [230, 220, 60]);
    img
}

fn venue_warm(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    let mut img = Image::new(w, h, [220, 95, 25]);
    img.fill_rect(0, 0, w as i64, (h / 3) as i64, [245, 210, 140]);
    img.fill_rect(cx, cy, cx + 8, cy + 8, [40, 20, 15]);
    img
}

fn venue_forest(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    let mut img = Image::new(w, h, [20, 175, 45]);
    img.fill_rect(0, (h / 2) as i64, w as i64, h as i64, [90, 220, 95]);
    img.fill_rect(cx, cy, cx + 6, cy + 6, [240, 40, 190]);
    img
}

fn panning_stripes(w: u32, h: u32, offset: u32) -> Image {
    let mut img = Image::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let color = if ((x + offset) / 4).is_multiple_of(2) { [15, 25, 35] } else { [235, 225, 215] };
            img.set_pixel(x, y, color);
        }
    }
    img
}

#[test]
fn metric_identities_and_histogram_properties() {
    let (black, white, red) =
        (Image::new(16, 16, [0; 3]), Image::new(16, 16, [255; 3]), Image::new(16, 16, [255, 0, 0]));
    assert_eq!(
        (frame_l1_delta(&black, &black).unwrap(), frame_hist_delta(&black, &black).unwrap()),
        (0.0, 0.0)
    );
    assert_eq!(
        (frame_l1_delta(&black, &white).unwrap(), frame_hist_delta(&black, &white).unwrap()),
        (1.0, 1.0)
    );
    assert!((frame_l1_delta(&black, &red).unwrap() - 1.0 / 3.0).abs() < 1e-6);
    assert!((frame_hist_delta(&black, &red).unwrap() - 1.0 / 3.0).abs() < 1e-6);

    let (s0, s1) = (panning_stripes(32, 16, 0), panning_stripes(32, 16, 4));
    assert!(frame_l1_delta(&s0, &s1).unwrap() > 0.70);
    assert_eq!(frame_hist_delta(&s0, &s1).unwrap(), 0.0);
}

#[test]
fn smooth_motion_and_same_palette_panning_have_zero_false_cuts() {
    let cfg = SceneCutConfig::default();
    let moving: Vec<Image> = (0..16).map(|t| venue_cool(32, 32, (t * 2) as i64 % 24, 12)).collect();
    assert!(detect_scene_cuts(&moving, &cfg).unwrap().is_empty());
    let panning: Vec<Image> = (0..12).map(|t| panning_stripes(32, 16, t * 4)).collect();
    assert!(detect_scene_cuts(&panning, &cfg).unwrap().is_empty());
}

#[test]
fn hard_venue_switch_detected_and_streaming_matches_batch_bit_for_bit() {
    let cfg = SceneCutConfig::default();
    let frames: Vec<Image> = (0..6)
        .map(|t| venue_cool(32, 32, 4 + t * 2, 10))
        .chain((0..6).map(|t| venue_warm(32, 32, 6 + t * 2, 14)))
        .chain((0..5).map(|t| venue_forest(32, 32, 2 + t * 2, 8)))
        .collect();

    let batch_cuts = detect_scene_cuts(&frames, &cfg).unwrap();
    assert_eq!(batch_cuts.iter().map(|c| c.frame_index).collect::<Vec<_>>(), vec![6, 12]);
    for c in &batch_cuts {
        assert!(c.l1_delta >= cfg.l1_threshold && c.l1_delta <= 1.0);
        assert!(c.hist_delta >= cfg.hist_threshold && c.hist_delta <= 1.0);
        assert_eq!(c.score, 0.5 * (c.l1_delta + c.hist_delta));
    }

    let mut det = SceneCutDetector::new(cfg).unwrap();
    let streamed: Vec<_> = frames.iter().filter_map(|f| det.push(f).unwrap()).collect();
    assert_eq!((det.frames_seen(), streamed), (frames.len(), batch_cuts.clone()));

    det.reset();
    let streamed_raw: Vec<_> =
        frames.iter().filter_map(|f| det.push_rgb24(f.width, f.height, &f.data).unwrap()).collect();
    assert_eq!(streamed_raw, batch_cuts);
}

#[test]
fn flash_frame_and_consecutive_cut_cooldown_respected() {
    let frames: Vec<Image> = (0..5)
        .map(|t| venue_cool(32, 32, 4 + t, 10))
        .chain(std::iter::once(Image::new(32, 32, [250; 3])))
        .chain((0..3).map(|t| venue_cool(32, 32, 10 + t, 10)))
        .chain((0..5).map(|t| venue_warm(32, 32, 4 + t, 12)))
        .collect();

    for (min_shot_len, want) in [(4, vec![5, 9]), (1, vec![5, 6, 9])] {
        let cuts =
            detect_scene_cuts(&frames, &SceneCutConfig { min_shot_len, ..Default::default() }).unwrap();
        assert_eq!(
            cuts.iter().map(|c| c.frame_index).collect::<Vec<_>>(),
            want,
            "min_shot_len={min_shot_len}"
        );
    }
}

#[test]
fn adaptive_ratio_suppresses_high_motion_false_cuts_while_catching_hard_cuts() {
    let (a, b) = (Image::new(16, 16, [50; 3]), Image::new(16, 16, [115; 3]));
    let moderate_jump = Image::new(16, 16, [220; 3]);
    let cfg = SceneCutConfig::default();
    let frames_mod = vec![a.clone(), b.clone(), a.clone(), b.clone(), a.clone(), b.clone(), moderate_jump];
    assert!(detect_scene_cuts(&frames_mod, &cfg).unwrap().is_empty());

    let hard_jump = Image::new(16, 16, [255; 3]);
    let frames_hard = vec![a.clone(), b.clone(), a.clone(), b.clone(), a, hard_jump];
    let cuts = detect_scene_cuts(&frames_hard, &cfg).unwrap();
    assert_eq!((cuts.len(), cuts[0].frame_index), (1, 5));
}

#[test]
fn split_into_shots_preserves_boundaries_and_drops_tiny_fragments() {
    let mk = |idx: usize| SceneCut { frame_index: idx, l1_delta: 0.7, hist_delta: 0.8, score: 0.75 };
    let sp = |s, e| ShotSpan { start_frame: s, end_frame_exclusive: e };

    assert!(split_into_shots(0, &[], 1).is_empty() && split_into_shots(0, &[], 0).is_empty());
    assert_eq!(split_into_shots(1, &[], 1), vec![sp(0, 1)]);
    assert_eq!(split_into_shots(1, &[], 0), vec![sp(0, 1)]);
    assert!(split_into_shots(1, &[], 2).is_empty() && split_into_shots(3, &[], 4).is_empty());
    assert_eq!(split_into_shots(5, &[mk(2)], 0), vec![sp(0, 2), sp(2, 5)]);
    assert_eq!(split_into_shots(10, &[], 4), vec![sp(0, 10)]);

    let spans = split_into_shots(16, &[mk(2), mk(8), mk(10)], 4);
    assert_eq!(spans, vec![sp(2, 8), sp(10, 16)]);
    assert_eq!((spans[0].len(), spans[0].is_empty()), (6, false));

    let messy = vec![mk(0), mk(12), mk(5), mk(5), mk(99), mk(12)];
    assert_eq!(split_into_shots(15, &messy, 3), vec![sp(0, 5), sp(5, 12), sp(12, 15)]);
}

#[test]
fn invalid_inputs_and_configs_return_explicit_errors() {
    for bad in [
        SceneCutConfig { l1_threshold: 0.0, ..Default::default() },
        SceneCutConfig { l1_threshold: -0.1, ..Default::default() },
        SceneCutConfig { l1_threshold: 1.01, ..Default::default() },
        SceneCutConfig { l1_threshold: f32::NAN, ..Default::default() },
        SceneCutConfig { l1_threshold: f32::INFINITY, ..Default::default() },
        SceneCutConfig { hist_threshold: 0.0, ..Default::default() },
        SceneCutConfig { hist_threshold: 1.5, ..Default::default() },
        SceneCutConfig { hist_threshold: f32::NAN, ..Default::default() },
        SceneCutConfig { adaptive_ratio: 0.99, ..Default::default() },
        SceneCutConfig { adaptive_ratio: f32::NAN, ..Default::default() },
        SceneCutConfig { adaptive_ratio: f32::INFINITY, ..Default::default() },
        SceneCutConfig { min_shot_len: 0, ..Default::default() },
    ] {
        assert!(
            bad.validate().is_err()
                && SceneCutDetector::new(bad).is_err()
                && detect_scene_cuts(&[], &bad).is_err()
        );
    }

    let empty = Image { width: 0, height: 0, data: Vec::new() };
    let (ok16, ok24) = (Image::new(16, 16, [10, 20, 30]), Image::new(24, 16, [10, 20, 30]));
    let bad_buf = Image { width: 16, height: 16, data: vec![0; 10] };
    for (a, b) in [(&empty, &empty), (&ok16, &ok24), (&ok16, &bad_buf), (&bad_buf, &ok16)] {
        assert!(frame_l1_delta(a, b).is_err() && frame_hist_delta(a, b).is_err());
    }
    let cfg = SceneCutConfig::default();
    assert!(detect_scene_cuts(std::slice::from_ref(&empty), &cfg).is_err());
    assert!(detect_scene_cuts(&[ok16.clone(), ok24], &cfg).is_err());
    assert!(detect_scene_cuts(&[ok16, bad_buf], &cfg).is_err());
}

const SHARD: &str = "shards/train-0000.fep";

fn write_loose(dir: &TestDir, id: &str, frames: &[Option<Image>]) {
    let steps: String = (0..frames.len() - 1)
        .map(|t| format!("{{\"action\":{},\"reward\":0.0,\"done\":0}}\n", t % 2))
        .collect();
    write_loose_ep(&dir.join(format!("episodes/train/{id}")), frames, &steps, None);
}

fn write_loose_manifest(dir: &TestDir) {
    write_discrete_world_manifest(
        dir.path(),
        WorldStorage::Frames,
        FrameCodec::Png,
        [24, 24],
        &["left", "right"],
        true,
        WorldSplits { train: vec!["episodes/train".into()], val: vec![], test: vec![] },
    );
}

fn venue_switch(len: i64) -> Vec<Image> {
    (0..len)
        .map(|t| venue_cool(24, 24, 2 + t, 8))
        .chain((0..len).map(|t| venue_warm(24, 24, 2 + t, 10)))
        .collect()
}

#[test]
fn check_world_and_detect_dataset_scene_cuts_on_synthetic_fep() {
    let dir = TestDir::new("world-scene-cut-fep");
    let clean_imgs: Vec<_> = (0..10).map(|t| venue_cool(24, 24, 2 + t, 8)).collect();
    let cut_imgs = venue_switch(5);
    write_packed_train_world(
        dir.path(),
        FrameCodec::RawRgb24,
        [24, 24],
        &["left", "stay", "right"],
        &[("ep_clean", &clean_imgs), ("ep_with_cut", &cut_imgs)],
    );

    let legacy_opts = WorldCheckOptions::default();
    assert!(legacy_opts.check_scene_cuts.is_none());
    assert!(check_world(dir.path(), &legacy_opts).unwrap().is_clean());
    assert_eq!(serde_json::from_str::<WorldCheckOptions>("{}").unwrap(), legacy_opts);

    let cut_opts = WorldCheckOptions { check_scene_cuts: Some(SceneCutConfig::default()), ..legacy_opts };
    let cut_report = check_world(dir.path(), &cut_opts).unwrap();
    assert!(!cut_report.has_errors() && cut_report.warning_count() == 1);
    let issue = &cut_report.issues[0];
    assert_eq!(
        (issue.kind, issue.severity, issue.episode_id.as_deref()),
        (WorldCheckKind::SceneCut, Severity::Warning, Some("ep_with_cut"))
    );
    assert!(issue.message.contains("[5]"), "{}", issue.message);

    let loaded = open_world(dir.path()).unwrap();
    let ds_cuts = detect_dataset_scene_cuts(&loaded.train, &SceneCutConfig::default()).unwrap();
    assert_eq!(ds_cuts.len(), 2);
    assert_eq!((&ds_cuts[0].0, ds_cuts[0].1.is_empty()), (&"ep_clean".to_string(), true));
    assert_eq!(
        (&ds_cuts[1].0, &ds_cuts[1].1),
        (&"ep_with_cut".to_string(), &detect_scene_cuts(&cut_imgs, &SceneCutConfig::default()).unwrap())
    );

    let bad_opts = WorldCheckOptions {
        check_scene_cuts: Some(SceneCutConfig { l1_threshold: f32::NAN, ..Default::default() }),
        ..Default::default()
    };
    assert!(check_world(dir.path(), &bad_opts).is_err());
}

#[test]
fn check_world_scene_cuts_work_on_loose_frames_and_headers_only_mode() {
    let dir = TestDir::new("world-scene-cut-loose");
    write_loose(&dir, "ep_loose_cut", &venue_switch(4).into_iter().map(Some).collect::<Vec<_>>());
    write_loose_manifest(&dir);

    let opts = WorldCheckOptions {
        verify_frames: false,
        verify_digests: false,
        check_scene_cuts: Some(SceneCutConfig::default()),
    };
    let rep = check_world(dir.path(), &opts).unwrap();
    assert!(!rep.has_errors() && rep.warning_count() == 1);
    assert_eq!(
        (rep.issues[0].kind, rep.issues[0].episode_id.as_deref()),
        (WorldCheckKind::SceneCut, Some("ep_loose_cut"))
    );
    assert!(rep.issues[0].message.contains("[4]"), "{}", rep.issues[0].message);
}

#[test]
fn check_world_scene_cut_resumes_after_size_change_and_corrupt_frames() {
    let dir = TestDir::new("world-scene-cut-resume");
    let solid = |size, value| Some(Image::new(size, size, [value; 3]));
    write_loose(&dir, "ep_size_change", &[solid(24, 0), solid(32, 0), solid(32, 255)]);
    write_loose(&dir, "ep_corrupt_mid", &[solid(24, 0), None, solid(24, 0), solid(24, 255)]);
    write_loose_manifest(&dir);

    let opts = WorldCheckOptions {
        verify_frames: false,
        verify_digests: false,
        check_scene_cuts: Some(SceneCutConfig::default()),
    };
    let rep = check_world(dir.path(), &opts).unwrap();
    assert!(!rep.is_clean());
    for (id, cut) in [("ep_size_change", "[2]"), ("ep_corrupt_mid", "[3]")] {
        for (kind, text) in [(WorldCheckKind::Other, "frame 1"), (WorldCheckKind::SceneCut, cut)] {
            assert!(
                rep.issues.iter().any(|i| i.episode_id.as_deref() == Some(id)
                    && i.kind == kind
                    && i.message.contains(text)),
                "expected {kind:?} containing {text} for {id}: {:?}",
                rep.issues
            );
        }
    }
}

#[test]
fn detect_dataset_scene_cuts_handles_empty_episode_and_png_fallback() {
    let mem = discrete_world_ds(
        [24, 24],
        &["a", "b"],
        false,
        false,
        vec![discrete_episode("ep_empty", vec![], vec![], None, None, None)],
    );
    assert_eq!(
        detect_dataset_scene_cuts(mem.as_ref(), &SceneCutConfig::default()).unwrap(),
        vec![("ep_empty".to_string(), Vec::new())]
    );

    let dir = TestDir::new("world-scene-cut-png-fep");
    write_packed_train_world(
        dir.path(),
        FrameCodec::Png,
        [24, 24],
        &["left", "right"],
        &[("ep_png", &venue_switch(4))],
    );
    let cuts = detect_dataset_scene_cuts(&open_world(dir.path()).unwrap().train, &SceneCutConfig::default())
        .unwrap();
    assert_eq!(
        (cuts.len(), cuts[0].0.as_str(), cuts[0].1.len(), cuts[0].1[0].frame_index),
        (1, "ep_png", 1, 4)
    );
}

#[test]
fn packed_frame_errors_distinguish_read_failure_from_bad_pixels() {
    use WorldCheckKind::{CorruptFrame, Other, SceneCut};
    let dir = TestDir::new("world-scene-cut-bad-frame");
    let images = [255, 0, 0, 255].map(|v| Image::new(24, 24, [v; 3]));
    for codec in [FrameCodec::Png, FrameCodec::RawRgb24] {
        write_packed_train_world(dir.path(), codec, [24, 24], &["a", "b"], &[("test", &images)]);
        let mut bytes = std::fs::read(dir.join(SHARD)).unwrap();
        let second = folo_data::world::FEP_HEADER_SIZE + 16 + 4 + images.len() * 8 + 4;
        for length in [0, u32::MAX] {
            bytes[second..second + 4].copy_from_slice(&length.to_le_bytes());
            std::fs::write(dir.join(SHARD), &bytes).unwrap();
            for verify_frames in [false, true] {
                let opts = WorldCheckOptions {
                    verify_frames,
                    verify_digests: false,
                    check_scene_cuts: Some(SceneCutConfig::default()),
                };
                let report = check_world(dir.path(), &opts).unwrap();
                let corrupt = verify_frames || length == u32::MAX;
                let plain =
                    check_world(dir.path(), &WorldCheckOptions { check_scene_cuts: None, ..opts }).unwrap();
                assert_eq!(plain.issues.len(), usize::from(corrupt), "{plain:?}");
                assert_eq!(plain.issues, report.issues[..usize::from(corrupt)]);
                let expected =
                    if corrupt { &[CorruptFrame, Other, SceneCut][..] } else { &[Other, SceneCut] };
                assert_eq!(report.frames_checked, 4);
                assert_eq!(report.issues.iter().map(|i| i.kind).collect::<Vec<_>>(), expected, "{report:?}");
                let reason =
                    if length == 0 && codec == FrameCodec::RawRgb24 { "malformed" } else { "unreadable" };
                assert!(
                    report.issues[usize::from(corrupt)]
                        .message
                        .contains(&format!("frame 1: scene-cut check skipped {reason} frame"))
                );
                assert!(report.issues.last().unwrap().message.contains("[3]"));
            }
        }
    }
}
