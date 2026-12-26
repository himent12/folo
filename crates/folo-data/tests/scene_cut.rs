mod common;

use common::{fep_header, world_manifest};
use folo_data::Image;
use folo_data::check::Severity;
use folo_data::dataset::Split;
use folo_data::world::{
    ActionSpace, DoneFlag, EpisodeTransitions, EpisodeWrite, FepWriter, FrameCodec, InMemoryEpisode,
    InMemoryWorldDataset, SceneCut, SceneCutConfig, SceneCutDetector, ShotSpan, WORLD_MANIFEST_FILE,
    WorldCheckKind, WorldCheckOptions, WorldSplits, WorldStorage, check_world, detect_dataset_scene_cuts,
    detect_scene_cuts, encode_frame, frame_hist_delta, frame_l1_delta, open_world, split_into_shots,
};
use folo_test_support::TestDir;

/// Renders a cool blue-teal venue with a moving bright sprite at `(cx, cy)`.
fn venue_cool(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    let mut img = Image::new(w, h, [20, 40, 80]);
    img.fill_rect(0, (h / 2) as i64, w as i64, h as i64, [30, 75, 110]);
    img.fill_rect(cx, cy, cx + 6, cy + 6, [230, 220, 60]);
    img
}

/// Renders a warm orange-crimson venue with a distinct layout and palette.
fn venue_warm(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    let mut img = Image::new(w, h, [220, 95, 25]);
    img.fill_rect(0, 0, w as i64, (h / 3) as i64, [245, 210, 140]);
    img.fill_rect(cx, cy, cx + 8, cy + 8, [40, 20, 15]);
    img
}

/// Renders a green-forest venue for multi-cut sequences.
fn venue_forest(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    let mut img = Image::new(w, h, [20, 175, 45]);
    img.fill_rect(0, (h / 2) as i64, w as i64, h as i64, [90, 220, 95]);
    img.fill_rect(cx, cy, cx + 6, cy + 6, [240, 40, 190]);
    img
}

/// Renders a periodic vertical stripe pattern shifted horizontally by `offset` (same exact palette!).
fn panning_stripes(w: u32, h: u32, offset: u32) -> Image {
    let mut img = Image::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let band = ((x + offset) / 4) % 2;
            let color = if band == 0 { [15, 25, 35] } else { [235, 225, 215] };
            img.set_pixel(x, y, color);
        }
    }
    img
}

#[test]
fn metric_identities_and_histogram_properties() {
    let black = Image::new(16, 16, [0, 0, 0]);
    let white = Image::new(16, 16, [255, 255, 255]);
    assert_eq!(frame_l1_delta(&black, &black).unwrap(), 0.0);
    assert_eq!(frame_hist_delta(&black, &black).unwrap(), 0.0);
    assert_eq!(frame_l1_delta(&black, &white).unwrap(), 1.0);
    assert_eq!(frame_hist_delta(&black, &white).unwrap(), 1.0);

    // Shifting only the R channel into a disjoint bin gives exact 1/3 TV distance.
    let red = Image::new(16, 16, [255, 0, 0]);
    assert!((frame_l1_delta(&black, &red).unwrap() - 1.0 / 3.0).abs() < 1e-6);
    assert!((frame_hist_delta(&black, &red).unwrap() - 1.0 / 3.0).abs() < 1e-6);

    // Fast horizontal pan of an identical stripe palette has high L1 but exact 0.0 histogram delta.
    let s0 = panning_stripes(32, 16, 0);
    let s1 = panning_stripes(32, 16, 4);
    assert!(frame_l1_delta(&s0, &s1).unwrap() > 0.70);
    assert_eq!(frame_hist_delta(&s0, &s1).unwrap(), 0.0);
}

#[test]
fn smooth_motion_and_same_palette_panning_have_zero_false_cuts() {
    let cfg = SceneCutConfig::default();

    // Smooth object motion inside one venue.
    let moving: Vec<Image> = (0..16).map(|t| venue_cool(32, 32, (t * 2) as i64 % 24, 12)).collect();
    assert!(detect_scene_cuts(&moving, &cfg).unwrap().is_empty());

    // Aggressive camera pan across a high-contrast pattern with unchanged colour palette.
    let panning: Vec<Image> = (0..12).map(|t| panning_stripes(32, 16, t * 4)).collect();
    assert!(detect_scene_cuts(&panning, &cfg).unwrap().is_empty());
}

#[test]
fn hard_venue_switch_detected_and_streaming_matches_batch_bit_for_bit() {
    let cfg = SceneCutConfig::default();
    let mut frames = Vec::new();
    for t in 0..6 {
        frames.push(venue_cool(32, 32, 4 + t * 2, 10));
    }
    for t in 0..6 {
        frames.push(venue_warm(32, 32, 6 + t * 2, 14));
    }
    for t in 0..5 {
        frames.push(venue_forest(32, 32, 2 + t * 2, 8));
    }

    let batch_cuts = detect_scene_cuts(&frames, &cfg).unwrap();
    assert_eq!(batch_cuts.len(), 2, "expected 2 cuts, got {batch_cuts:?}");
    assert_eq!(batch_cuts[0].frame_index, 6);
    assert_eq!(batch_cuts[1].frame_index, 12);
    for c in &batch_cuts {
        assert!(c.l1_delta >= cfg.l1_threshold && c.l1_delta <= 1.0);
        assert!(c.hist_delta >= cfg.hist_threshold && c.hist_delta <= 1.0);
        assert_eq!(c.score, 0.5 * (c.l1_delta + c.hist_delta));
    }

    let mut det = SceneCutDetector::new(cfg).unwrap();
    let mut streamed = Vec::new();
    for frame in &frames {
        if let Some(cut) = det.push(frame).unwrap() {
            streamed.push(cut);
        }
    }
    assert_eq!(det.frames_seen(), frames.len());
    assert_eq!(streamed, batch_cuts);

    // Reset and push via zero-copy RGB24 path: must agree bit-for-bit.
    det.reset();
    let mut streamed_raw = Vec::new();
    for frame in &frames {
        if let Some(cut) = det.push_rgb24(frame.width, frame.height, &frame.data).unwrap() {
            streamed_raw.push(cut);
        }
    }
    assert_eq!(streamed_raw, batch_cuts);
}

#[test]
fn flash_frame_and_consecutive_cut_cooldown_respected() {
    let cfg = SceneCutConfig { min_shot_len: 4, ..Default::default() };
    let mut frames = Vec::new();
    // 5 frames of cool venue (0..5)
    for t in 0..5 {
        frames.push(venue_cool(32, 32, 4 + t, 10));
    }
    // Single bright white flash frame at index 5, then immediate return to cool venue at index 6..9.
    frames.push(Image::new(32, 32, [250, 250, 250]));
    for t in 0..3 {
        frames.push(venue_cool(32, 32, 10 + t, 10));
    }
    // Genuine cut at index 9 (9 - 5 == 4 >= min_shot_len) to warm venue.
    for t in 0..5 {
        frames.push(venue_warm(32, 32, 4 + t, 12));
    }

    let cuts = detect_scene_cuts(&frames, &cfg).unwrap();
    let indices: Vec<usize> = cuts.iter().map(|c| c.frame_index).collect();
    // Index 5 fires; index 6 (return from flash) is suppressed by min_shot_len=4; index 9 fires.
    assert_eq!(indices, vec![5, 9], "unexpected cuts: {cuts:?}");

    // With min_shot_len = 1, consecutive cuts at both 5 and 6 fire.
    let cfg1 = SceneCutConfig { min_shot_len: 1, ..Default::default() };
    let cuts1 = detect_scene_cuts(&frames, &cfg1).unwrap();
    let indices1: Vec<usize> = cuts1.iter().map(|c| c.frame_index).collect();
    assert_eq!(indices1, vec![5, 6, 9], "unexpected cuts with min_shot_len=1: {cuts1:?}");
}

#[test]
fn adaptive_ratio_suppresses_high_motion_false_cuts_while_catching_hard_cuts() {
    // Build a high-motion sequence oscillating between two distinct grey-blue tones (delta ~ 0.25)
    // followed by a moderate jump (l1 ~ 0.40, hist = 1.0, score ~ 0.70) and an absolute hard cut.
    let a = Image::new(16, 16, [50, 50, 50]);
    let b = Image::new(16, 16, [115, 115, 115]); // l1 ~ 0.255, hist = 1.0 -> score ~ 0.627
    let moderate_jump = Image::new(16, 16, [220, 220, 220]); // from b: l1 ~ 0.412 < 0.55, score ~ 0.706

    let frames_mod = vec![a.clone(), b.clone(), a.clone(), b.clone(), a.clone(), b.clone(), moderate_jump];
    let cfg = SceneCutConfig::default();
    // Recent median score is ~0.627, so 2.5 * 0.627 > 0.706 -> suppressed!
    assert!(
        detect_scene_cuts(&frames_mod, &cfg).unwrap().is_empty(),
        "moderate jump during sustained high-delta motion should be suppressed by adaptive_ratio"
    );

    // An absolute hard cut (l1 >= 0.55, hist >= 0.45) overrides the adaptive gate.
    let hard_jump = Image::new(16, 16, [255, 255, 255]); // from a=[50,50,50]: l1 = 205/255 = 0.804 >= 0.55
    let frames_hard = vec![a.clone(), b.clone(), a.clone(), b.clone(), a.clone(), hard_jump];
    let cuts = detect_scene_cuts(&frames_hard, &cfg).unwrap();
    assert_eq!(cuts.len(), 1);
    assert_eq!(cuts[0].frame_index, 5);
}

#[test]
fn split_into_shots_preserves_boundaries_and_drops_tiny_fragments() {
    let mk = |idx: usize| SceneCut { frame_index: idx, l1_delta: 0.7, hist_delta: 0.8, score: 0.75 };

    // Empty sequence -> empty spans; single frame & `min_frames == 0` handled cleanly.
    assert!(split_into_shots(0, &[], 1).is_empty());
    assert!(split_into_shots(0, &[], 0).is_empty());
    assert_eq!(split_into_shots(1, &[], 1), vec![ShotSpan { start_frame: 0, end_frame_exclusive: 1 }]);
    assert_eq!(split_into_shots(1, &[], 0), vec![ShotSpan { start_frame: 0, end_frame_exclusive: 1 }]);
    assert!(split_into_shots(1, &[], 2).is_empty());
    assert_eq!(
        split_into_shots(5, &[mk(2)], 0),
        vec![
            ShotSpan { start_frame: 0, end_frame_exclusive: 2 },
            ShotSpan { start_frame: 2, end_frame_exclusive: 5 },
        ]
    );

    // No cuts -> single span if >= min_frames.
    assert_eq!(split_into_shots(10, &[], 4), vec![ShotSpan { start_frame: 0, end_frame_exclusive: 10 }]);
    assert!(split_into_shots(3, &[], 4).is_empty());

    // Leading fragment [0, 2) and middle fragment [8, 10) dropped; trailing [10, 16) kept.
    let cuts = vec![mk(2), mk(8), mk(10)];
    let spans = split_into_shots(16, &cuts, 4);
    assert_eq!(
        spans,
        vec![
            ShotSpan { start_frame: 2, end_frame_exclusive: 8 },
            ShotSpan { start_frame: 10, end_frame_exclusive: 16 },
        ]
    );
    assert_eq!(spans[0].len(), 6);
    assert!(!spans[0].is_empty());

    // Unsorted, duplicate, zero, and out-of-range cut indices are normalised cleanly.
    let messy = vec![mk(0), mk(12), mk(5), mk(5), mk(99), mk(12)];
    let norm = split_into_shots(15, &messy, 3);
    assert_eq!(
        norm,
        vec![
            ShotSpan { start_frame: 0, end_frame_exclusive: 5 },
            ShotSpan { start_frame: 5, end_frame_exclusive: 12 },
            ShotSpan { start_frame: 12, end_frame_exclusive: 15 },
        ]
    );
}

#[test]
fn invalid_inputs_and_configs_return_explicit_errors() {
    // Invalid configs.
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
        assert!(bad.validate().is_err(), "expected invalid config error for {bad:?}");
        assert!(SceneCutDetector::new(bad).is_err());
        assert!(detect_scene_cuts(&[], &bad).is_err());
    }

    // Empty images and dimension/buffer mismatches.
    let empty = Image { width: 0, height: 0, data: Vec::new() };
    let ok16 = Image::new(16, 16, [10, 20, 30]);
    let ok24 = Image::new(24, 16, [10, 20, 30]);
    let bad_buf = Image { width: 16, height: 16, data: vec![0; 10] };

    assert!(frame_l1_delta(&empty, &empty).is_err());
    assert!(frame_hist_delta(&empty, &empty).is_err());
    assert!(frame_l1_delta(&ok16, &ok24).is_err());
    assert!(frame_hist_delta(&ok16, &ok24).is_err());
    assert!(frame_l1_delta(&ok16, &bad_buf).is_err());
    assert!(frame_hist_delta(&bad_buf, &ok16).is_err());

    let cfg = SceneCutConfig::default();
    assert!(detect_scene_cuts(std::slice::from_ref(&empty), &cfg).is_err());
    assert!(detect_scene_cuts(&[ok16.clone(), ok24.clone()], &cfg).is_err());
    assert!(detect_scene_cuts(&[ok16.clone(), bad_buf], &cfg).is_err());
}

fn write_manifest(dir: &TestDir, storage: WorldStorage, codec: FrameCodec, names: &[&str], train: &str) {
    let splits = WorldSplits { train: vec![train.into()], val: vec![], test: vec![] };
    world_manifest(storage, codec, [24, 24], names, true, splits)
        .write_to(&dir.join(WORLD_MANIFEST_FILE))
        .unwrap();
}

const SHARD: &str = "shards/train-0000.fep";

fn write_packed(dir: &TestDir, codec: FrameCodec, names: &[&str], episodes: &[(&str, &[Image])]) {
    std::fs::create_dir_all(dir.join("shards")).unwrap();
    let count = names.len() as u32;
    let mut w = FepWriter::create(&dir.join(SHARD), fep_header(codec, false, count, 24, 24)).unwrap();
    for &(id, images) in episodes {
        let frames: Vec<_> = images.iter().map(|img| encode_frame(img, codec, 90).unwrap()).collect();
        let n = frames.len() - 1;
        let actions: Vec<_> = (0..n).map(|i| i as u32 % count).collect();
        w.write_episode(&EpisodeWrite {
            id,
            width: 24,
            height: 24,
            frames: &frames,
            actions_discrete: &actions,
            actions_continuous: &[],
            rewards: Some(&vec![0.0; n]),
            dones: Some(&vec![DoneFlag::Running; n]),
            meta_json: None,
        })
        .unwrap();
    }
    w.finish().unwrap();
    write_manifest(dir, WorldStorage::Packed, codec, names, SHARD);
}

// A missing image in the fixture represents an unreadable PNG on disk.
fn write_loose(dir: &TestDir, id: &str, frames: &[Option<Image>]) {
    let ep = dir.join(format!("episodes/train/{id}"));
    for (i, image) in frames.iter().enumerate() {
        let path = ep.join(format!("frames/{i:04}.png"));
        match image {
            Some(img) => common::save_img(img, &path, folo_data::ImageFormat::Png),
            None => common::write(&path, b"not-a-valid-png"),
        }
    }
    let steps: String = (0..frames.len() - 1)
        .map(|t| format!("{{\"action\":{},\"reward\":0.0,\"done\":0}}\n", t % 2))
        .collect();
    common::write(&ep.join("steps.jsonl"), steps);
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
    write_packed(
        &dir,
        FrameCodec::RawRgb24,
        &["left", "stay", "right"],
        &[("ep_clean", &clean_imgs), ("ep_with_cut", &cut_imgs)],
    );

    // 1. Legacy default (`check_scene_cuts: None`): completely clean report.
    let legacy_opts = WorldCheckOptions::default();
    assert!(legacy_opts.check_scene_cuts.is_none());
    let legacy_report = check_world(dir.path(), &legacy_opts).unwrap();
    assert!(legacy_report.is_clean(), "expected clean legacy report, got {:?}", legacy_report.issues);

    // 2. Serde default on WorldCheckOptions preserves `check_scene_cuts: None`.
    let parsed_opts: WorldCheckOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(parsed_opts, legacy_opts);

    // 3. Opt-in `check_scene_cuts: Some(SceneCutConfig::default())` emits Warning, zero Errors.
    let cut_opts = WorldCheckOptions { check_scene_cuts: Some(SceneCutConfig::default()), ..legacy_opts };
    let cut_report = check_world(dir.path(), &cut_opts).unwrap();
    assert!(!cut_report.has_errors(), "scene cuts must be non-fatal warnings: {:?}", cut_report.issues);
    assert_eq!(cut_report.warning_count(), 1, "expected exactly 1 warning: {:?}", cut_report.issues);
    let issue = &cut_report.issues[0];
    assert_eq!(issue.kind, WorldCheckKind::SceneCut);
    assert_eq!(issue.severity, Severity::Warning);
    assert_eq!(issue.episode_id.as_deref(), Some("ep_with_cut"));
    assert!(issue.message.contains("[5]"), "expected cut frame index 5 in message: {}", issue.message);

    // 4. Streaming `detect_dataset_scene_cuts` agrees with direct `detect_scene_cuts`.
    let loaded = open_world(dir.path()).unwrap();
    let ds_cuts = detect_dataset_scene_cuts(&loaded.train, &SceneCutConfig::default()).unwrap();
    assert_eq!(ds_cuts.len(), 2);
    assert_eq!(ds_cuts[0].0, "ep_clean");
    assert!(ds_cuts[0].1.is_empty());
    assert_eq!(ds_cuts[1].0, "ep_with_cut");
    assert_eq!(ds_cuts[1].1, detect_scene_cuts(&cut_imgs, &SceneCutConfig::default()).unwrap());

    // 5. Invalid `check_scene_cuts` config fails fast in `check_world`.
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
    write_manifest(&dir, WorldStorage::Frames, FrameCodec::Png, &["left", "right"], "episodes/train");

    // Even when `verify_frames: false`, opt-in `check_scene_cuts` still decodes and detects the cut.
    let opts = WorldCheckOptions {
        verify_frames: false,
        verify_digests: false,
        check_scene_cuts: Some(SceneCutConfig::default()),
    };
    let rep = check_world(dir.path(), &opts).unwrap();
    assert!(!rep.has_errors(), "{:?}", rep.issues);
    assert_eq!(rep.warning_count(), 1, "{:?}", rep.issues);
    assert_eq!(rep.issues[0].kind, WorldCheckKind::SceneCut);
    assert_eq!(rep.issues[0].episode_id.as_deref(), Some("ep_loose_cut"));
    assert!(rep.issues[0].message.contains("[4]"), "{}", rep.issues[0].message);
}

#[test]
fn check_world_scene_cut_resumes_after_size_change_and_corrupt_frames() {
    let dir = TestDir::new("world-scene-cut-resume");

    let solid = |size, value| Some(Image::new(size, size, [value; 3]));
    write_loose(&dir, "ep_size_change", &[solid(24, 0), solid(32, 0), solid(32, 255)]);
    write_loose(&dir, "ep_corrupt_mid", &[solid(24, 0), None, solid(24, 0), solid(24, 255)]);
    write_manifest(&dir, WorldStorage::Frames, FrameCodec::Png, &["left", "right"], "episodes/train");

    // With `verify_frames: false`, neither size change nor unreadable frame may stay silent,
    // and cuts after reseeding must preserve original episode indices ([2] and [3]).
    let opts_no_verify = WorldCheckOptions {
        verify_frames: false,
        verify_digests: false,
        check_scene_cuts: Some(SceneCutConfig::default()),
    };
    let rep = check_world(dir.path(), &opts_no_verify).unwrap();
    assert!(!rep.is_clean(), "incomplete coverage and cuts must be reported");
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
    // 1. Empty 0-frame episode in InMemoryWorldDataset must not panic.
    let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into()] };
    let mem = InMemoryWorldDataset {
        split: Split::Train,
        action_space: space,
        fps: 30.0,
        resolution: [24, 24],
        has_rewards: false,
        has_dones: false,
        episodes: vec![InMemoryEpisode {
            id: "ep_empty".into(),
            frames: Vec::new(),
            transitions: EpisodeTransitions {
                actions_discrete: Vec::new(),
                actions_continuous: Vec::new(),
                rewards: None,
                dones: None,
            },
            meta_json: None,
        }],
    };
    let empty_cuts = detect_dataset_scene_cuts(&mem, &SceneCutConfig::default()).unwrap();
    assert_eq!(empty_cuts, vec![("ep_empty".to_string(), Vec::new())]);

    // 2. Non-RawRgb24 packed shard (PNG) exercises `get_frame` decode fallback cleanly.
    let dir = TestDir::new("world-scene-cut-png-fep");
    write_packed(&dir, FrameCodec::Png, &["left", "right"], &[("ep_png", &venue_switch(4))]);
    let loaded = open_world(dir.path()).unwrap();
    let cuts = detect_dataset_scene_cuts(&loaded.train, &SceneCutConfig::default()).unwrap();
    assert_eq!(cuts.len(), 1);
    assert_eq!(cuts[0].0, "ep_png");
    assert_eq!(cuts[0].1.len(), 1);
    assert_eq!(cuts[0].1[0].frame_index, 4);
}

#[test]
fn packed_frame_errors_distinguish_read_failure_from_bad_pixels() {
    use WorldCheckKind::{CorruptFrame, Other, SceneCut};
    let dir = TestDir::new("world-scene-cut-bad-frame");
    // The gap at frame 1 must reset the detector. Comparing across it would add a false cut at 2.
    let images = [255, 0, 0, 255].map(|v| Image::new(24, 24, [v; 3]));
    for codec in [FrameCodec::Png, FrameCodec::RawRgb24] {
        write_packed(&dir, codec, &["a", "b"], &[("test", &images)]);
        let mut bytes = std::fs::read(dir.join(SHARD)).unwrap();
        // FEP v1: header, episode header, 4-byte ID, four u64 offsets, then u32 lengths.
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
                let no_cuts = WorldCheckOptions { check_scene_cuts: None, ..opts };
                let plain = check_world(dir.path(), &no_cuts).unwrap();
                assert_eq!(plain.issues.len(), usize::from(corrupt), "{plain:?}");
                assert_eq!(plain.issues, report.issues[..usize::from(corrupt)]);
                let expected =
                    if corrupt { &[CorruptFrame, Other, SceneCut][..] } else { &[Other, SceneCut] };
                assert_eq!(report.frames_checked, 4);
                assert_eq!(report.issues.iter().map(|i| i.kind).collect::<Vec<_>>(), expected, "{report:?}");
                let warning = &report.issues[usize::from(corrupt)];
                let malformed = length == 0 && codec == FrameCodec::RawRgb24;
                let reason = if malformed { "malformed" } else { "unreadable" };
                assert!(
                    warning.message.contains(&format!("frame 1: scene-cut check skipped {reason} frame"))
                );
                assert!(report.issues.last().unwrap().message.contains("[3]"));
            }
        }
    }
}
