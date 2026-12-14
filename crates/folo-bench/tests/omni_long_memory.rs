//! Integration tests for the 1, 5, 10, and 30 second long-horizon occlusion memory benchmark
//! (`folo_bench::omni::long_memory`).

use folo_bench::omni::{
    CopyLastOmniEntry, DEFAULT_LONG_MEMORY_DURATIONS, LONG_MEMORY_BENCH_VERSION, LongMemoryConfig,
    LongMemoryEntry, LongMemoryOccluder, LongMemoryRegime, LongMemoryReport, OmniBenchError, OmniEntry,
    OmniEntryLongMemoryAdapter, OmniStepOut, PersistentSlotOracleBaseline, ShortBufferMemoryBaseline,
    StatelessMemoryBaseline, evaluate_long_memory, generate_long_memory_episode,
};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, EnvConfig};
use folo_vision::{Detection, TrackConfig, TrackedDetection, Xyxy};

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
        (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FullBlackout),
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

        // 1. Stateless baseline: 0% in-occlusion recall/mAP and 0% post-occlusion re-ID at every horizon,
        //    while still accurately detecting visible targets on reappearance (mAP@50 == 1.0).
        assert_eq!(stateless.half_life_frames, None);
        for h in &stateless.horizons {
            assert_eq!(h.in_occlusion_recall_iou50, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.in_occlusion_map50, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_reid_rate, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_map50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.mean_occlusion_center_err_norm, None);
            assert!(h.occluded_target_samples > 0 && h.reappear_target_samples > 0);
        }

        // 2. Short-buffer baseline (max_age = 30): retains 100% re-ID at 1s (30 frames), then drops
        //    to 0% at 5s/10s/30s (150/300/900 frames), yielding half_life_frames == 90.0.
        assert_eq!(short.half_life_frames, Some(90.0), "{regime:?}/{occluder:?}");
        assert_eq!(short.horizons[0].reappearance_reid_rate, 1.0, "{regime:?}/{occluder:?}");
        for h in &short.horizons[1..] {
            assert_eq!(h.reappearance_reid_rate, 0.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.reappearance_map50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
        }
        if regime == LongMemoryRegime::StationaryHidden {
            assert_eq!(short.horizons[0].in_occlusion_recall_iou50, 1.0);
            assert!((short.horizons[1].in_occlusion_recall_iou50 - 30.0 / 150.0).abs() < 1e-12);
            assert!((short.horizons[2].in_occlusion_recall_iou50 - 30.0 / 300.0).abs() < 1e-12);
            assert!((short.horizons[3].in_occlusion_recall_iou50 - 30.0 / 900.0).abs() < 1e-12);
        }

        // 3. Persistent-slot oracle baseline: 100% in-occlusion recall & mAP@50, 0.0 drift, and
        //    100% re-ID across ALL horizons up to 900 frames (30 seconds).
        assert_eq!(persistent.half_life_frames, None);
        for h in &persistent.horizons {
            assert_eq!(h.in_occlusion_recall_iou50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
            assert_eq!(h.in_occlusion_map50, 1.0, "{regime:?}/{occluder:?} D={}", h.duration_frames);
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
fn anti_shortcut_pixels_paired_initial_layouts_and_continuous_moving_boundaries() {
    for (regime, occluder) in [
        (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FixedCurtain),
        (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FullBlackout),
        (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FixedCurtain),
        (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FullBlackout),
    ] {
        let cfg_a = LongMemoryConfig {
            durations: vec![30, 150],
            episodes: 1,
            regime,
            occluder,
            seed: 101,
            ..LongMemoryConfig::default()
        };
        let cfg_b = LongMemoryConfig { seed: 202, ..cfg_a.clone() };

        let ep_a_30 = generate_long_memory_episode(&cfg_a, 30, 0).unwrap();
        let ep_a_150 = generate_long_memory_episode(&cfg_a, 150, 0).unwrap();
        let ep_b_30 = generate_long_memory_episode(&cfg_b, 30, 0).unwrap();

        // Paired initial layouts across durations: warmup is identical for D=30 vs D=150.
        assert_eq!(ep_a_30.warmup, ep_a_150.warmup, "{regime:?}/{occluder:?} warmup must pair across D");
        assert_eq!(
            ep_a_30.occluded_targets[0], ep_a_150.occluded_targets[0],
            "{regime:?}/{occluder:?} occluded[0] must match across D"
        );

        // Hidden ground-truth coordinates genuinely differ across seeds, yet occluded pixels are identical.
        assert_ne!(ep_a_30.occluded_targets[0], ep_b_30.occluded_targets[0]);
        assert_eq!(ep_a_30.occluder_rect, ep_b_30.occluder_rect);
        assert_eq!(ep_a_30.occluded_frame.data, ep_b_30.occluded_frame.data);

        // All objects share class_id == 0.
        for t in &ep_a_30.warmup[0].targets {
            assert_eq!(t.class_id, 0);
        }

        // Continuous trajectory check across BOTH occlusion boundaries (|dx| <= 1.0, |dy| == 0.0).
        if regime == LongMemoryRegime::MovingBehindOccluder {
            let ep1 = generate_long_memory_episode(&cfg_a, 1, 0).unwrap();
            let last_warm = &ep1.warmup.last().unwrap().targets;
            let first_occ = &ep1.occluded_targets[0];
            let first_reap = &ep1.reappear[0].targets;
            for i in 0..cfg_a.num_objects {
                let dx_in = (first_occ[i].bbox.x1 - last_warm[i].bbox.x1).abs();
                let dy_in = (first_occ[i].bbox.y1 - last_warm[i].bbox.y1).abs();
                let dx_out = (first_reap[i].bbox.x1 - first_occ[i].bbox.x1).abs();
                let dy_out = (first_reap[i].bbox.y1 - first_occ[i].bbox.y1).abs();
                assert!(dx_in <= 1.0 + 1e-6 && dy_in == 0.0, "entry teleport: dx={dx_in} dy={dy_in}");
                assert!(dx_out <= 1.0 + 1e-6 && dy_out == 0.0, "exit teleport: dx={dx_out} dy={dy_out}");
            }
        }
    }
}

#[test]
fn anti_gaming_blocks_exhaustive_grid_spam_stateless_shortcuts_and_id_swaps() {
    let cfg =
        LongMemoryConfig { durations: vec![30, 150], episodes: 2, seed: 7, ..LongMemoryConfig::default() };

    // 1a. Sol's exact stateless attack: normal visible-frame detection + exhaustive 6x6 box-grid
    //     spam (distinct IDs) during occlusion must get 0% identity-locked occluded recall and
    //     near-zero hidden mAP@50.
    struct OcclusionGridSpammer {
        inner: StatelessMemoryBaseline,
    }
    impl LongMemoryEntry for OcclusionGridSpammer {
        fn name(&self) -> &str {
            "occlusion-grid-spammer"
        }
        fn reset(&mut self, warmup_frames: &[Image]) -> folo_bench::omni::Result<()> {
            self.inner.reset(warmup_frames)
        }
        fn step(&mut self, frame: &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>> {
            let visible = self.inner.step(frame)?;
            if !visible.is_empty() {
                return Ok(visible);
            }
            let mut out = Vec::new();
            let mut id = 10_000u64;
            for y in (0..=(frame.height - 6)).step_by(2) {
                for x in (0..=(frame.width - 6)).step_by(2) {
                    id += 1;
                    out.push(TrackedDetection {
                        track_id: id,
                        age: 1,
                        hits: 1,
                        class_id: 0,
                        score: 0.9,
                        bbox: Xyxy::new(x as f32, y as f32, (x + 6) as f32, (y + 6) as f32),
                    });
                }
            }
            Ok(out)
        }
    }
    let spam_rep =
        evaluate_long_memory(&cfg, &mut OcclusionGridSpammer { inner: StatelessMemoryBaseline::new() })
            .unwrap();
    for h in &spam_rep.horizons {
        assert_eq!(h.in_occlusion_recall_iou50, 0.0, "occlusion grid spammer must earn 0% occluded recall");
        assert!(
            h.in_occlusion_map50 < 0.05,
            "occlusion grid spammer must have near-zero hidden mAP50: {}",
            h.in_occlusion_map50
        );
    }

    // 1b. Blind fixed-ID grid spammer across every frame (even reusing IDs from frame 0) is still
    //     capped by the per-frame prediction budget and fails both recall and hidden mAP@50.
    struct BlindFixedGridSpammer;
    impl LongMemoryEntry for BlindFixedGridSpammer {
        fn name(&self) -> &str {
            "blind-grid-spammer"
        }
        fn reset(&mut self, _warmup_frames: &[Image]) -> folo_bench::omni::Result<()> {
            Ok(())
        }
        fn step(&mut self, frame: &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>> {
            let mut out = Vec::new();
            let mut id = 10_000u64;
            for y in (0..=(frame.height - 6)).step_by(2) {
                for x in (0..=(frame.width - 6)).step_by(2) {
                    id += 1;
                    out.push(TrackedDetection {
                        track_id: id,
                        age: 1,
                        hits: 1,
                        class_id: 0,
                        score: 0.9,
                        bbox: Xyxy::new(x as f32, y as f32, (x + 6) as f32, (y + 6) as f32),
                    });
                }
            }
            Ok(out)
        }
    }
    let blind_rep = evaluate_long_memory(&cfg, &mut BlindFixedGridSpammer).unwrap();
    for h in &blind_rep.horizons {
        assert!(
            h.in_occlusion_recall_iou50 < 0.25,
            "blind grid spammer must stay capped well below 0.5 recall: {}",
            h.in_occlusion_recall_iou50
        );
        assert!(
            h.in_occlusion_map50 < 0.05,
            "blind grid spammer must have near-zero hidden mAP50: {}",
            h.in_occlusion_map50
        );
    }

    // 2. Stateless visible-feature ID assigner (class_id + 1 OR top-to-bottom rank order) cannot
    //    solve re-ID because instances share class_id = 0 and a reappearance distractor shifts rank.
    struct StatelessRankAssigner {
        inner: StatelessMemoryBaseline,
    }
    impl LongMemoryEntry for StatelessRankAssigner {
        fn name(&self) -> &str {
            "stateless-rank-assigner"
        }
        fn reset(&mut self, warmup_frames: &[Image]) -> folo_bench::omni::Result<()> {
            self.inner.reset(warmup_frames)
        }
        fn step(&mut self, frame: &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>> {
            let mut dets = self.inner.step(frame)?;
            dets.sort_by(|a, b| {
                a.bbox.y1.total_cmp(&b.bbox.y1).then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            });
            for (idx, d) in dets.iter_mut().enumerate() {
                d.track_id = (idx + 1) as u64;
            }
            Ok(dets)
        }
    }
    let rank_rep =
        evaluate_long_memory(&cfg, &mut StatelessRankAssigner { inner: StatelessMemoryBaseline::new() })
            .unwrap();
    for h in &rank_rep.horizons {
        assert_eq!(h.reappearance_reid_rate, 0.0, "stateless rank assigner must fail re-ID");
        assert_eq!(h.in_occlusion_recall_iou50, 0.0);
    }

    // 3. Swapping track_ids on reappearance drops reappearance_reid_rate to 0.0 while keeping mAP50 = 1.0.
    struct SwappingReappearEntry {
        inner: PersistentSlotOracleBaseline,
        step_idx: usize,
        swap_after: usize,
    }
    impl LongMemoryEntry for SwappingReappearEntry {
        fn name(&self) -> &str {
            "id-swapper"
        }
        fn reset(&mut self, warmup_frames: &[Image]) -> folo_bench::omni::Result<()> {
            self.step_idx = 0;
            self.inner.reset(warmup_frames)
        }
        fn step(&mut self, frame: &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>> {
            let mut dets = self.inner.step(frame)?;
            if self.step_idx > self.swap_after && dets.len() >= 2 {
                let first_id = dets[0].track_id;
                let n = dets.len();
                for i in 0..n - 1 {
                    dets[i].track_id = dets[i + 1].track_id;
                }
                dets[n - 1].track_id = first_id;
            }
            self.step_idx += 1;
            Ok(dets)
        }
    }
    let cfg_swap =
        LongMemoryConfig { durations: vec![10], episodes: 1, seed: 5, ..LongMemoryConfig::default() };
    let mut swapper =
        SwappingReappearEntry { inner: PersistentSlotOracleBaseline::new(), step_idx: 0, swap_after: 10 };
    let swap_rep = evaluate_long_memory(&cfg_swap, &mut swapper).unwrap();
    assert_eq!(swap_rep.horizons[0].reappearance_reid_rate, 0.0);
    assert_eq!(swap_rep.horizons[0].reappearance_map50, 1.0);
}

#[test]
fn temporal_adapter_clears_stale_actions_and_ingests_each_warmup_frame_once() {
    struct RecordingEntry {
        events: Vec<String>,
        reset_action_lens: Vec<(usize, usize)>,
        reset_resolutions: Vec<[u32; 2]>,
    }
    impl OmniEntry for RecordingEntry {
        fn name(&self) -> &str {
            "recording-omni"
        }
        fn detect_static(&mut self, _frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.events.push("detect_static".into());
            Ok((Vec::new(), 0.1))
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.events.push(format!("reset:{}", ctx.context_frames.len()));
            self.reset_action_lens.push((ctx.context_actions.len(), ctx.prefix_actions.len()));
            self.reset_resolutions.push(ctx.env_config.resolution);
            Ok(())
        }
        fn step_observe(
            &mut self,
            _frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            assert!(prev_action.is_none(), "long-memory adapter must pass prev_action=None");
            self.events.push("step_observe".into());
            Ok(Vec::new())
        }
        fn step_rollout(&mut self, _action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            unreachable!("not used by long_memory")
        }
    }

    let stale_ctx = WorldRolloutContext {
        env_name: "arena".into(),
        env_config: EnvConfig { resolution: [128, 128], ..EnvConfig::default() },
        action_space: ActionSpace::Discrete { names: vec!["noop".into()] },
        episode_seed: 1,
        context_frames: Vec::new(),
        context_actions: vec![Action::Discrete(0); 3],
        prefix_actions: vec![Action::Discrete(0); 5],
    };
    let rec =
        RecordingEntry { events: Vec::new(), reset_action_lens: Vec::new(), reset_resolutions: Vec::new() };
    let mut adapter =
        OmniEntryLongMemoryAdapter::with_temporal_context(rec, stale_ctx, TrackConfig::default()).unwrap();

    let cfg = LongMemoryConfig {
        resolution: [64, 64],
        durations: vec![2],
        warmup_frames: 4,
        reappear_frames: 3,
        episodes: 1,
        seed: 1,
        ..LongMemoryConfig::default()
    };
    let _ = evaluate_long_memory(&cfg, &mut adapter).unwrap();
    let rec = adapter.into_inner();
    assert_eq!(rec.reset_action_lens, vec![(0, 0)]);
    assert_eq!(rec.reset_resolutions, vec![[64, 64]]);
    // warmup_frames=4 -> reset gets [F0] (1 frame) + detect_static(F0) + step_observe(F1, F2) = 2 calls,
    // then step() calls step_observe for pre_frame (1) + occluded (2) + reappear (3) = 6 calls => 8 total.
    assert_eq!(rec.events[0], "reset:1");
    assert_eq!(rec.events[1], "detect_static");
    assert_eq!(rec.events.iter().filter(|e| e.as_str() == "step_observe").count(), 8);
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

    let default_from_json: LongMemoryConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(default_from_json, LongMemoryConfig::default());
}

#[test]
fn adapter_and_duplicate_id_sanitization_plus_small_resolution_support() {
    let cfg =
        LongMemoryConfig { durations: vec![5, 30], episodes: 1, seed: 3, ..LongMemoryConfig::default() };

    let mut adapter = OmniEntryLongMemoryAdapter::new(CopyLastOmniEntry::new());
    let rep = evaluate_long_memory(&cfg, &mut adapter).unwrap();
    assert_eq!(rep.entry_name, "copy-last-omni");
    assert!(rep.horizons.iter().all(|h| {
        h.in_occlusion_recall_iou50 == 0.0 && h.reappearance_reid_rate == 0.0 && h.reappearance_map50 == 0.0
    }));

    let bad_track = TrackConfig { min_hits: 0, ..TrackConfig::default() };
    assert!(matches!(
        OmniEntryLongMemoryAdapter::with_track_config(CopyLastOmniEntry::new(), bad_track),
        Err(OmniBenchError::Config(_))
    ));

    // 32x32 with long warmup_frames = 10 still gives exact 100% persistent oracle accuracy.
    let small_cfg = LongMemoryConfig {
        resolution: [32, 32],
        warmup_frames: 10,
        durations: vec![15, 60],
        episodes: 2,
        num_objects: 2,
        regime: LongMemoryRegime::MovingBehindOccluder,
        occluder: LongMemoryOccluder::FixedCurtain,
        seed: 9,
        ..LongMemoryConfig::default()
    };
    let small_rep = evaluate_long_memory(&small_cfg, &mut PersistentSlotOracleBaseline::new()).unwrap();
    for h in &small_rep.horizons {
        assert_eq!(h.in_occlusion_recall_iou50, 1.0);
        assert_eq!(h.reappearance_reid_rate, 1.0);
        assert_eq!(h.mean_occlusion_center_err_norm, Some(0.0));
    }

    // Duplicate track_id anti-gaming & malformed/zero-score detection sanitization.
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
                d.track_id = 1;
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
                class_id: 0,
                score: 0.0, // rejected because score <= 0.0
                bbox: Xyxy::new(1.0, 1.0, 10.0, 10.0),
            });
            dets.push(TrackedDetection {
                track_id: 101,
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
fn config_validation_rejects_invalid_and_oversized_inputs() {
    let base = LongMemoryConfig::default();
    let invalid = [
        LongMemoryConfig { fps: 0.0, ..base.clone() },
        LongMemoryConfig { fps: -30.0, ..base.clone() },
        LongMemoryConfig { fps: f64::NAN, ..base.clone() },
        LongMemoryConfig { fps: f64::INFINITY, ..base.clone() },
        LongMemoryConfig { fps: f64::MIN_POSITIVE * 1e-300, ..base.clone() }, // duration_secs -> Inf
        LongMemoryConfig { durations: vec![], ..base.clone() },
        LongMemoryConfig { durations: vec![0, 30], ..base.clone() },
        LongMemoryConfig { durations: vec![30, 30], ..base.clone() },
        LongMemoryConfig { durations: vec![u32::MAX], ..base.clone() }, // target history OOM
        LongMemoryConfig {
            resolution: [1024, 1024],
            warmup_frames: 100,
            reappear_frames: 100,
            episodes: 100,
            ..base.clone()
        },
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
