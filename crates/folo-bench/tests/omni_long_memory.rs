//! Integration tests for the 5–30 second long-horizon occlusion memory benchmark
//! (`folo_bench::omni::long_memory`).

use folo_bench::omni::{
    CopyLastOmniEntry, DEFAULT_LONG_MEMORY_DURATIONS, LONG_MEMORY_BENCH_VERSION, LongMemoryConfig,
    LongMemoryEntry, LongMemoryOccluder, LongMemoryRegime, LongMemoryReport, OmniBenchError,
    OmniEntryLongMemoryAdapter, PersistentSlotOracleBaseline, ShortBufferMemoryBaseline,
    StatelessMemoryBaseline, evaluate_long_memory, generate_long_memory_episode,
};
use folo_data::Image;
use folo_vision::{TrackConfig, TrackedDetection, Xyxy};

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

#[test]
fn full_30s_memory_curves_separate_stateless_short_buffer_and_persistent_oracle() {
    assert_eq!(DEFAULT_LONG_MEMORY_DURATIONS, [30, 150, 300, 900]);

    for (regime, occluder) in [
        (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FixedCurtain),
        (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FullBlackout),
        (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FixedCurtain),
    ] {
        let cfg = LongMemoryConfig { regime, occluder, episodes: 2, seed: 11, ..LongMemoryConfig::default() };

        let stateless = evaluate_long_memory(&cfg, &mut StatelessMemoryBaseline::new()).unwrap();
        let short = evaluate_long_memory(&cfg, &mut ShortBufferMemoryBaseline::new()).unwrap();
        let persistent = evaluate_long_memory(&cfg, &mut PersistentSlotOracleBaseline::new()).unwrap();

        for rep in [&stateless, &short, &persistent] {
            assert_eq!(rep.engine_version, LONG_MEMORY_BENCH_VERSION);
            assert_eq!(rep.fingerprint.len(), 32);
            assert_eq!(
                rep.horizons.iter().map(|h| h.duration_frames).collect::<Vec<_>>(),
                vec![30, 150, 300, 900]
            );
            assert_eq!(
                rep.horizons.iter().map(|h| h.duration_secs).collect::<Vec<_>>(),
                vec![1.0, 5.0, 10.0, 30.0]
            );
        }

        // 1. Stateless baseline: 0% in-occlusion recall and 0% post-occlusion re-ID at every horizon,
        //    while still accurately detecting visible targets on reappearance (mAP@50 == 1.0).
        assert_eq!(stateless.half_life_frames, None);
        for h in &stateless.horizons {
            assert_eq!(h.in_occlusion_recall_iou50, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_reid_rate, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_map50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.mean_occlusion_center_err_norm, None);
            assert!(h.occluded_target_samples > 0 && h.reappear_target_samples > 0);
        }

        // 2. Short-buffer baseline (max_age = 30): retains 100% re-ID at 1s (30 frames), then drops
        //    to 0% at 5s/10s/30s (150/300/900 frames), yielding half_life_frames == 90.0.
        assert_eq!(short.half_life_frames, Some(90.0));
        assert_eq!(short.horizons[0].reappearance_reid_rate, 1.0);
        for h in &short.horizons[1..] {
            assert_eq!(h.reappearance_reid_rate, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_map50, 1.0);
        }
        if regime == LongMemoryRegime::StationaryHidden {
            assert_eq!(short.horizons[0].in_occlusion_recall_iou50, 1.0);
            assert!((short.horizons[1].in_occlusion_recall_iou50 - 30.0 / 150.0).abs() < 1e-12);
            assert!((short.horizons[2].in_occlusion_recall_iou50 - 30.0 / 300.0).abs() < 1e-12);
            assert!((short.horizons[3].in_occlusion_recall_iou50 - 30.0 / 900.0).abs() < 1e-12);
        }

        // 3. Persistent-slot oracle baseline: 100% in-occlusion recall, 0.0 drift, and 100% re-ID
        //    across ALL horizons up to 900 frames (30 seconds).
        assert_eq!(persistent.half_life_frames, None);
        for h in &persistent.horizons {
            assert_eq!(h.in_occlusion_recall_iou50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_reid_rate, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_map50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.mean_occlusion_center_err_norm, Some(0.0));
        }

        assert_ne!(stateless.fingerprint, short.fingerprint);
        assert_ne!(short.fingerprint, persistent.fingerprint);
        assert_ne!(stateless.fingerprint, persistent.fingerprint);
    }
}

#[test]
fn anti_shortcut_fixed_occluder_pixels_are_target_position_invariant() {
    for (regime, occluder) in [
        (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FixedCurtain),
        (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FullBlackout),
        (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FixedCurtain),
    ] {
        let cfg_a = LongMemoryConfig {
            durations: vec![30],
            episodes: 1,
            regime,
            occluder,
            seed: 101,
            ..LongMemoryConfig::default()
        };
        let cfg_b = LongMemoryConfig { seed: 202, ..cfg_a.clone() };

        let ep_a = generate_long_memory_episode(&cfg_a, 30, 0).unwrap();
        let ep_b = generate_long_memory_episode(&cfg_b, 30, 0).unwrap();

        // Hidden ground-truth coordinates genuinely differ across seeds...
        assert_ne!(
            ep_a.occluded_targets[0], ep_b.occluded_targets[0],
            "{regime:?}/{occluder:?} must vary hidden target positions across seeds"
        );
        // ...yet the occluded frame pixels and static occluder rect are bit-for-bit identical!
        assert_eq!(
            ep_a.occluder_rect, ep_b.occluder_rect,
            "{regime:?}/{occluder:?} occluder rect must not depend on target position"
        );
        assert_eq!(
            ep_a.occluded_frame.data, ep_b.occluded_frame.data,
            "{regime:?}/{occluder:?} occluded frame leaked hidden target pixels"
        );

        // Every scored occluded target is 100% covered by the static occluder.
        for frame_targets in &ep_a.occluded_targets {
            for t in frame_targets {
                assert!(t.fully_occluded);
                assert!(
                    t.bbox.x1 >= ep_a.occluder_rect.x1
                        && t.bbox.y1 >= ep_a.occluder_rect.y1
                        && t.bbox.x2 <= ep_a.occluder_rect.x2
                        && t.bbox.y2 <= ep_a.occluder_rect.y2,
                    "hidden target {:?} escaped static occluder {:?}",
                    t.bbox,
                    ep_a.occluder_rect
                );
            }
        }
    }
}

#[test]
fn determinism_across_rayon_threads_and_json_roundtrip() {
    let cfg = LongMemoryConfig {
        durations: vec![150, 5, 30], // deliberately unsorted to verify canonical ascending output
        episodes: 3,
        regime: LongMemoryRegime::MovingBehindOccluder,
        seed: 42,
        ..LongMemoryConfig::default()
    };
    let run = || evaluate_long_memory(&cfg, &mut ShortBufferMemoryBaseline::with_max_age(30)).unwrap();
    let (r1, r2, r4) = (in_pool(1, &run), in_pool(2, &run), in_pool(4, &run));
    assert_eq!(r1, r2);
    assert_eq!(r1, r4);
    assert_eq!(r1.horizons.iter().map(|h| h.duration_frames).collect::<Vec<_>>(), vec![5, 30, 150]);
    assert_eq!(r1.half_life_frames, Some(90.0));

    let json = serde_json::to_string(&r1).unwrap();
    let parsed: LongMemoryReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, r1);
}

#[test]
fn adapter_and_anti_gaming_sanitization() {
    let cfg =
        LongMemoryConfig { durations: vec![5, 30], episodes: 1, seed: 3, ..LongMemoryConfig::default() };

    // OmniEntryLongMemoryAdapter wraps any OmniEntry cleanly.
    let mut adapter = OmniEntryLongMemoryAdapter::new(CopyLastOmniEntry::new());
    let rep = evaluate_long_memory(&cfg, &mut adapter).unwrap();
    assert_eq!(rep.entry_name, "copy-last-omni");
    assert!(rep.horizons.iter().all(|h| {
        h.in_occlusion_recall_iou50 == 0.0 && h.reappearance_reid_rate == 0.0 && h.reappearance_map50 == 0.0
    }));

    // Invalid TrackConfig is rejected at adapter construction.
    let bad_track = TrackConfig { min_hits: 0, ..TrackConfig::default() };
    assert!(matches!(
        OmniEntryLongMemoryAdapter::with_track_config(CopyLastOmniEntry::new(), bad_track),
        Err(OmniBenchError::Config(_))
    ));

    // Duplicate track_id anti-gaming & malformed detection sanitization.
    struct DuplicateIdAndMalformedEntry {
        inner: PersistentSlotOracleBaseline,
    }
    impl LongMemoryEntry for DuplicateIdAndMalformedEntry {
        fn name(&self) -> &str {
            "dup-id-cheater"
        }
        fn reset(&mut self, warmup_frames: &[Image]) -> folo_bench::omni::Result<()> {
            self.inner.reset(warmup_frames)
        }
        fn step(&mut self, frame: &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>> {
            let mut dets = self.inner.step(frame)?;
            for d in &mut dets {
                d.track_id = 1; // illegal duplicate track_id across all 3 objects
            }
            dets.push(TrackedDetection {
                track_id: 99,
                age: 1,
                hits: 1,
                class_id: 0,
                score: f32::NAN,
                bbox: Xyxy::new(1.0, 1.0, 10.0, 10.0),
            });
            dets.push(TrackedDetection {
                track_id: 100,
                age: 1,
                hits: 1,
                class_id: 999,
                score: 0.9,
                bbox: Xyxy::new(1.0, 1.0, 10.0, 10.0),
            });
            Ok(dets)
        }
    }

    let mut cheater = DuplicateIdAndMalformedEntry { inner: PersistentSlotOracleBaseline::new() };
    let cheat_rep = evaluate_long_memory(&cfg, &mut cheater).unwrap();
    for h in &cheat_rep.horizons {
        assert!(h.reappearance_reid_rate <= (1.0 / 3.0) + 1e-9);
        assert!(h.in_occlusion_recall_iou50 <= (1.0 / 3.0) + 1e-9);
    }
}

#[test]
fn config_validation_rejects_invalid_inputs() {
    let base = LongMemoryConfig::default();
    let invalid = [
        LongMemoryConfig { fps: 0.0, ..base.clone() },
        LongMemoryConfig { fps: -30.0, ..base.clone() },
        LongMemoryConfig { fps: f64::NAN, ..base.clone() },
        LongMemoryConfig { fps: f64::INFINITY, ..base.clone() },
        LongMemoryConfig { durations: vec![], ..base.clone() },
        LongMemoryConfig { durations: vec![0, 30], ..base.clone() },
        LongMemoryConfig { durations: vec![30, 30], ..base.clone() },
        LongMemoryConfig { resolution: [16, 64], ..base.clone() },
        LongMemoryConfig { resolution: [64, 16], ..base.clone() },
        LongMemoryConfig { resolution: [2048, 64], ..base.clone() },
        LongMemoryConfig { warmup_frames: 3, ..base.clone() },
        LongMemoryConfig { reappear_frames: 2, ..base.clone() },
        LongMemoryConfig { num_objects: 0, ..base.clone() },
        LongMemoryConfig { num_objects: 9, ..base.clone() },
        LongMemoryConfig { resolution: [32, 32], num_objects: 8, ..base.clone() },
        LongMemoryConfig { episodes: 0, ..base.clone() },
    ];
    let mut entry = StatelessMemoryBaseline::new();
    for bad in invalid {
        assert!(matches!(evaluate_long_memory(&bad, &mut entry), Err(OmniBenchError::Config(_))), "{bad:?}");
    }
    assert!(matches!(generate_long_memory_episode(&base, 0, 0), Err(OmniBenchError::Config(_))));
}
