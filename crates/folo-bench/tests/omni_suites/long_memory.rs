//! Integration tests for the 1, 5, 10, and 30 second long-horizon occlusion memory benchmark
//! (`folo_bench::omni::long_memory`).

use std::cell::RefCell;
use std::rc::Rc;

use super::common::{
    WrapOmni, assert_close_f64, assert_json_roundtrip, assert_omni_config_err, assert_thread_deterministic,
};
use folo_bench::omni::{
    CopyLastOmniEntry, DEFAULT_LONG_MEMORY_DURATIONS, LONG_MEMORY_BENCH_VERSION, LongMemoryConfig,
    LongMemoryEntry, LongMemoryOccluder, LongMemoryRegime, OmniEntryLongMemoryAdapter,
    PersistentSlotOracleBaseline, ShortBufferMemoryBaseline, StatelessMemoryBaseline, evaluate_long_memory,
    generate_long_memory_episode,
};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, EnvConfig};
use folo_vision::{TrackConfig, TrackedDetection, Xyxy};

const ALL_REGIME_OCCLUDERS: [(LongMemoryRegime, LongMemoryOccluder); 4] = [
    (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FixedCurtain),
    (LongMemoryRegime::StationaryHidden, LongMemoryOccluder::FullBlackout),
    (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FixedCurtain),
    (LongMemoryRegime::MovingBehindOccluder, LongMemoryOccluder::FullBlackout),
];

/// Generic closure-mapped [`LongMemoryEntry`] wrapper replacing per-case test adapter structs.
struct MapLongMemory<E, R, S> {
    name: &'static str,
    inner: E,
    on_reset: R,
    on_step: S,
}

impl<E, R, S> LongMemoryEntry for MapLongMemory<E, R, S>
where
    E: LongMemoryEntry,
    R: FnMut(&mut E, &[Image]) -> folo_bench::omni::Result<()>,
    S: FnMut(&mut E, &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>>,
{
    fn name(&self) -> &str {
        self.name
    }
    fn reset(&mut self, warmup_frames: &[Image]) -> folo_bench::omni::Result<()> {
        (self.on_reset)(&mut self.inner, warmup_frames)
    }
    fn step(&mut self, frame: &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>> {
        (self.on_step)(&mut self.inner, frame)
    }
}

fn map_step<E: LongMemoryEntry>(
    name: &'static str,
    inner: E,
    on_step: impl FnMut(&mut E, &Image) -> folo_bench::omni::Result<Vec<TrackedDetection>>,
) -> impl LongMemoryEntry {
    MapLongMemory { name, inner, on_reset: E::reset, on_step }
}

fn td(track_id: u64, class_id: u32, score: f32, bbox: Xyxy) -> TrackedDetection {
    TrackedDetection { track_id, age: 1, hits: 1, class_id, score, bbox }
}

#[test]
fn full_30s_memory_curves_separate_stateless_short_buffer_and_persistent_oracle() {
    assert_eq!(DEFAULT_LONG_MEMORY_DURATIONS, [30, 150, 300, 900]);

    for (regime, occluder) in ALL_REGIME_OCCLUDERS {
        let cfg = LongMemoryConfig { regime, occluder, episodes: 2, seed: 11, ..LongMemoryConfig::default() };

        let stateless = evaluate_long_memory(&cfg, &mut StatelessMemoryBaseline::new()).unwrap();
        let short = evaluate_long_memory(&cfg, &mut ShortBufferMemoryBaseline::new()).unwrap();
        let persistent = evaluate_long_memory(&cfg, &mut PersistentSlotOracleBaseline::new()).unwrap();

        for rep in [&stateless, &short, &persistent] {
            assert_eq!((rep.engine_version, rep.fingerprint.len()), (LONG_MEMORY_BENCH_VERSION, 32));
            assert_eq!(
                rep.horizons.iter().map(|h| h.duration_frames).collect::<Vec<_>>(),
                [30, 150, 300, 900]
            );
            assert_eq!(
                rep.horizons.iter().map(|h| h.duration_secs).collect::<Vec<_>>(),
                [1.0, 5.0, 10.0, 30.0]
            );
        }

        // 1. Stateless baseline: 0% in-occlusion recall/mAP and 0% re-ID, 1.0 reappearance mAP@50.
        assert_eq!(stateless.half_life_frames, None);
        for h in &stateless.horizons {
            assert_eq!(
                (
                    h.in_occlusion_recall_iou50,
                    h.in_occlusion_map50,
                    h.reappearance_reid_rate,
                    h.reappearance_map50,
                    h.mean_occlusion_center_err_norm
                ),
                (0.0, 0.0, 0.0, 1.0, None),
                "{regime:?}/{occluder:?} D={}",
                h.duration_frames
            );
            assert!(h.occluded_target_samples > 0 && h.reappear_target_samples > 0);
        }

        // 2. Short-buffer baseline (max_age = 30): 100% re-ID at 1s, 0% at 5s/10s/30s -> half_life = 90.0.
        assert_eq!(short.half_life_frames, Some(90.0), "{regime:?}/{occluder:?}");
        assert_eq!(short.horizons[0].reappearance_reid_rate, 1.0, "{regime:?}/{occluder:?}");
        for h in &short.horizons[1..] {
            assert_eq!(
                (h.reappearance_reid_rate, h.reappearance_map50),
                (0.0, 1.0),
                "{regime:?}/{occluder:?} D={}",
                h.duration_frames
            );
        }
        if regime == LongMemoryRegime::StationaryHidden {
            assert_eq!(short.horizons[0].in_occlusion_recall_iou50, 1.0);
            for (idx, denom) in [(1, 150.0), (2, 300.0), (3, 900.0)] {
                assert_close_f64(
                    short.horizons[idx].in_occlusion_recall_iou50,
                    30.0 / denom,
                    1e-12,
                    "short recall",
                );
            }
        }

        // 3. Persistent-slot oracle baseline: 100% across all horizons up to 900 frames (30s).
        assert_eq!(persistent.half_life_frames, None);
        for h in &persistent.horizons {
            assert_eq!(
                (
                    h.in_occlusion_recall_iou50,
                    h.in_occlusion_map50,
                    h.reappearance_reid_rate,
                    h.reappearance_map50,
                    h.mean_occlusion_center_err_norm
                ),
                (1.0, 1.0, 1.0, 1.0, Some(0.0)),
                "{regime:?}/{occluder:?} D={}",
                h.duration_frames
            );
        }

        assert_ne!(stateless.fingerprint, short.fingerprint);
        assert_ne!(short.fingerprint, persistent.fingerprint);
        assert_ne!(stateless.fingerprint, persistent.fingerprint);
    }
}

#[test]
fn anti_shortcut_pixels_paired_initial_layouts_and_continuous_moving_boundaries() {
    for (regime, occluder) in ALL_REGIME_OCCLUDERS {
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
        assert!(ep_a_30.warmup[0].targets.iter().all(|t| t.class_id == 0));

        // Continuous trajectory check across BOTH occlusion boundaries (|dx| <= 1.0, |dy| == 0.0).
        if regime == LongMemoryRegime::MovingBehindOccluder {
            let ep1 = generate_long_memory_episode(&cfg_a, 1, 0).unwrap();
            let last_warm = &ep1.warmup.last().unwrap().targets;
            let first_occ = &ep1.occluded_targets[0];
            let first_reap = &ep1.reappear[0].targets;
            for i in 0..cfg_a.num_objects {
                for (label, a, b) in [
                    ("entry", last_warm[i].bbox, first_occ[i].bbox),
                    ("exit", first_occ[i].bbox, first_reap[i].bbox),
                ] {
                    let (dx, dy) = ((b.x1 - a.x1).abs(), (b.y1 - a.y1).abs());
                    assert!(dx <= 1.0 + 1e-6 && dy == 0.0, "{label} teleport: dx={dx} dy={dy}");
                }
            }
        }
    }
}

#[test]
fn anti_gaming_blocks_exhaustive_grid_spam_stateless_shortcuts_and_id_swaps() {
    let cfg =
        LongMemoryConfig { durations: vec![30, 150], episodes: 2, seed: 7, ..LongMemoryConfig::default() };

    fn grid(frame: &Image) -> Vec<TrackedDetection> {
        let mut out = Vec::new();
        let mut id = 10_000u64;
        for y in (0..=(frame.height - 6)).step_by(2) {
            for x in (0..=(frame.width - 6)).step_by(2) {
                id += 1;
                out.push(td(id, 0, 0.9, Xyxy::new(x as f32, y as f32, (x + 6) as f32, (y + 6) as f32)));
            }
        }
        out
    }

    // 1a. Exhaustive 6x6 box-grid spam during occlusion gets 0% recall and near-zero hidden mAP@50.
    let mut spammer = map_step("occlusion-grid-spammer", StatelessMemoryBaseline::new(), |inner, frame| {
        let visible = inner.step(frame)?;
        Ok(if visible.is_empty() { grid(frame) } else { visible })
    });
    for h in &evaluate_long_memory(&cfg, &mut spammer).unwrap().horizons {
        assert_eq!(h.in_occlusion_recall_iou50, 0.0, "occlusion grid spammer must earn 0% occluded recall");
        assert!(h.in_occlusion_map50 < 0.05, "hidden mAP50={}", h.in_occlusion_map50);
    }

    // 1b. Blind fixed-ID grid spammer across every frame is capped by prediction budget.
    let mut blind =
        map_step("blind-grid-spammer", StatelessMemoryBaseline::new(), |_, frame| Ok(grid(frame)));
    for h in &evaluate_long_memory(&cfg, &mut blind).unwrap().horizons {
        assert!(h.in_occlusion_recall_iou50 < 0.25, "recall={}", h.in_occlusion_recall_iou50);
        assert!(h.in_occlusion_map50 < 0.05, "hidden mAP50={}", h.in_occlusion_map50);
    }

    // 2. Stateless top-to-bottom rank-order ID assigner cannot solve re-ID.
    let mut rank = map_step("stateless-rank-assigner", StatelessMemoryBaseline::new(), |inner, frame| {
        let mut dets = inner.step(frame)?;
        dets.sort_by(|a, b| a.bbox.y1.total_cmp(&b.bbox.y1).then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1)));
        for (idx, d) in dets.iter_mut().enumerate() {
            d.track_id = (idx + 1) as u64;
        }
        Ok(dets)
    });
    for h in &evaluate_long_memory(&cfg, &mut rank).unwrap().horizons {
        assert_eq!((h.reappearance_reid_rate, h.in_occlusion_recall_iou50), (0.0, 0.0));
    }

    // 3. Swapping track_ids on reappearance drops reappearance_reid_rate to 0.0 while keeping mAP50 = 1.0.
    let cfg_swap =
        LongMemoryConfig { durations: vec![10], episodes: 1, seed: 5, ..LongMemoryConfig::default() };
    let step_idx = Rc::new(std::cell::Cell::new(0usize));
    let (s_rst, s_step) = (step_idx.clone(), step_idx.clone());
    let mut swapper = MapLongMemory {
        name: "id-swapper",
        inner: PersistentSlotOracleBaseline::new(),
        on_reset: move |inner: &mut PersistentSlotOracleBaseline, w: &[Image]| {
            s_rst.set(0);
            inner.reset(w)
        },
        on_step: move |inner: &mut PersistentSlotOracleBaseline, frame: &Image| {
            let mut dets = inner.step(frame)?;
            if s_step.get() > 10 && dets.len() >= 2 {
                let first_id = dets[0].track_id;
                let n = dets.len();
                for i in 0..n - 1 {
                    dets[i].track_id = dets[i + 1].track_id;
                }
                dets[n - 1].track_id = first_id;
            }
            s_step.set(s_step.get() + 1);
            Ok(dets)
        },
    };
    let swap_rep = evaluate_long_memory(&cfg_swap, &mut swapper).unwrap();
    assert_eq!(
        (swap_rep.horizons[0].reappearance_reid_rate, swap_rep.horizons[0].reappearance_map50),
        (0.0, 1.0)
    );
}

#[test]
fn temporal_adapter_clears_stale_actions_and_ingests_each_warmup_frame_once() {
    let events = Rc::new(RefCell::new(Vec::<String>::new()));
    let reset_action_lens = Rc::new(RefCell::new(Vec::<(usize, usize)>::new()));
    let reset_resolutions = Rc::new(RefCell::new(Vec::<[u32; 2]>::new()));
    let (e_det, e_rst, e_obs) = (events.clone(), events.clone(), events.clone());
    let (ral, rr) = (reset_action_lens.clone(), reset_resolutions.clone());

    let rec = WrapOmni::new(CopyLastOmniEntry::named("recording-omni"))
        .without_fork()
        .on_detect(move |_, _| {
            e_det.borrow_mut().push("detect_static".into());
            Ok((Vec::new(), 0.1))
        })
        .on_reset(move |_, ctx| {
            e_rst.borrow_mut().push(format!("reset:{}", ctx.context_frames.len()));
            ral.borrow_mut().push((ctx.context_actions.len(), ctx.prefix_actions.len()));
            rr.borrow_mut().push(ctx.env_config.resolution);
            Ok(())
        })
        .on_observe(move |_, _, prev| {
            assert!(prev.is_none(), "long-memory adapter must pass prev_action=None");
            e_obs.borrow_mut().push("step_observe".into());
            Ok(Vec::new())
        })
        .on_rollout(|_, _| unreachable!("not used by long_memory"));

    let stale_ctx = WorldRolloutContext {
        env_name: "arena".into(),
        env_config: EnvConfig { resolution: [128, 128], ..EnvConfig::default() },
        action_space: ActionSpace::Discrete { names: vec!["noop".into()] },
        episode_seed: 1,
        context_frames: Vec::new(),
        context_actions: vec![Action::Discrete(0); 3],
        prefix_actions: vec![Action::Discrete(0); 5],
    };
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
    let _ = adapter.into_inner();
    assert_eq!(*reset_action_lens.borrow(), vec![(0, 0)]);
    assert_eq!(*reset_resolutions.borrow(), vec![[64, 64]]);
    let ev = events.borrow();
    // warmup_frames=4 -> reset([F0]) + detect_static(F0) + step_observe(F1, F2) + step(pre+2 occ+3 reap) = 8.
    assert_eq!((ev[0].as_str(), ev[1].as_str()), ("reset:1", "detect_static"));
    assert_eq!(ev.iter().filter(|e| e.as_str() == "step_observe").count(), 8);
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
    let r1 = assert_thread_deterministic(&[2, 4], &|| {
        evaluate_long_memory(&cfg, &mut ShortBufferMemoryBaseline::with_max_age(30)).unwrap()
    });
    assert_eq!(r1.horizons.iter().map(|h| h.duration_frames).collect::<Vec<_>>(), [5, 30, 150]);
    assert_eq!(r1.half_life_frames, Some(90.0));
    assert_json_roundtrip(&r1);
    assert_eq!(serde_json::from_str::<LongMemoryConfig>("{}").unwrap(), LongMemoryConfig::default());
}

#[test]
fn adapter_and_duplicate_id_sanitization_plus_small_resolution_support() {
    let cfg =
        LongMemoryConfig { durations: vec![5, 30], episodes: 1, seed: 3, ..LongMemoryConfig::default() };

    let mut adapter = OmniEntryLongMemoryAdapter::new(CopyLastOmniEntry::new());
    let rep = evaluate_long_memory(&cfg, &mut adapter).unwrap();
    assert_eq!(rep.entry_name, "copy-last-omni");
    assert!(rep.horizons.iter().all(|h| {
        (h.in_occlusion_recall_iou50, h.reappearance_reid_rate, h.reappearance_map50) == (0.0, 0.0, 0.0)
    }));

    let bad_track = TrackConfig { min_hits: 0, ..TrackConfig::default() };
    assert_omni_config_err(
        OmniEntryLongMemoryAdapter::with_track_config(CopyLastOmniEntry::new(), bad_track),
        "bad track config",
    );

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
    for h in &evaluate_long_memory(&small_cfg, &mut PersistentSlotOracleBaseline::new()).unwrap().horizons {
        assert_eq!(
            (h.in_occlusion_recall_iou50, h.reappearance_reid_rate, h.mean_occlusion_center_err_norm),
            (1.0, 1.0, Some(0.0))
        );
    }

    // Duplicate track_id anti-gaming & malformed/zero-score detection sanitization.
    let box1 = Xyxy::new(1.0, 1.0, 10.0, 10.0);
    let mut cheater = map_step("dup-id-cheater", PersistentSlotOracleBaseline::new(), move |inner, frame| {
        let mut dets = inner.step(frame)?;
        for d in &mut dets {
            d.track_id = 1;
        }
        dets.extend([td(99, 0, f32::NAN, box1), td(100, 0, 0.0, box1), td(101, 999, 0.9, box1)]);
        Ok(dets)
    });
    for h in &evaluate_long_memory(&cfg, &mut cheater).unwrap().horizons {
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
        assert_omni_config_err(evaluate_long_memory(&bad, &mut entry), &format!("{bad:?}"));
    }
    assert_omni_config_err(generate_long_memory_episode(&base, 0, 0), "duration=0");
}
