//! Head-to-head tests comparing [`OmniOracleEntry`], [`OracleDetectorTrackerEntry`],
//! [`DetectorTrackerOmniEntry`], and [`StatelessOracleVisionEntry`] across alternating occlusion,
//! sustained occlusion, linear vs nonlinear event forecasts, Object ACS, and tracking identity.

use folo_bench::omni::{
    ClosureFrameDetector, DetectorTrackerOmniEntry, OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig, OmniEntry,
    OmniOracleEntry, OmniStepOut, OmniStressCondition, OracleDetectorTrackerEntry, Result as BenchResult,
    StatelessOracleVisionEntry, apply_stress, evaluate_omni_entry, evaluate_tracker_comparison,
};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, EnvConfig, PolicyKind, create_env};
use folo_vision::{Detection, TrackedDetection, Xyxy};

fn h2h_config(env_name: &str) -> OmniBenchConfig {
    OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [64, 64],
        episodes: 4,
        context_len: 4,
        horizon: 12,
        forecast_horizons: vec![1, 2, 4, 8],
        stress_conditions: vec![("occlusion".into(), 3), ("sustained_occlusion".into(), 3)],
        counterfactual_pairs: 4,
        policy: PolicyKind::default(),
        seed: 7,
        eval_mpc_episodes: 0,
        continuous: false,
        ..OmniBenchConfig::default()
    }
}

#[test]
fn detector_tracker_beats_stateless_on_alternating_occlusion_and_omni_beats_tracker_on_nonlinear_and_acs() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1);

    // 1. Sustained occlusion stress generator is deterministic and burst-structured (3 occluded, 2 visible).
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let (frame, boxes) = (env.reset(42).frame, env.render_boxes());
    assert_eq!(
        OmniStressCondition::parse("sustained_occlusion").unwrap(),
        OmniStressCondition::SustainedOcclusion
    );
    assert_eq!(
        OmniStressCondition::parse("sustained-occlusion").unwrap(),
        OmniStressCondition::SustainedOcclusion
    );
    let s1 = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 1, 99).unwrap();
    let s1_repeat = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 1, 99).unwrap();
    assert_eq!(s1, s1_repeat);
    assert_ne!(s1.data, frame.data);

    // 2. OracleDetectorTrackerEntry beats StatelessOracleVisionEntry on alternating occlusion!
    let cfg_arena = h2h_config("arena");
    let stateless_rep = evaluate_omni_entry(&cfg_arena, &mut StatelessOracleVisionEntry::new()).unwrap();
    let tracker_rep = evaluate_omni_entry(&cfg_arena, &mut OracleDetectorTrackerEntry::new()).unwrap();

    let s_occ = stateless_rep.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    let t_occ = tracker_rep.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    assert_eq!(s_occ.recovery_delta_map50, Some(0.0));
    assert!(
        t_occ.recovery_delta_map50.unwrap() > 0.0,
        "OracleDetectorTrackerEntry must recover occluded detections via Kalman coasting: got {:?}",
        t_occ
    );
    assert!(
        t_occ.temporal_map50 > s_occ.temporal_map50,
        "OracleDetectorTrackerEntry ({:.3}) must beat StatelessOracleVisionEntry ({:.3}) on alternating occlusion",
        t_occ.temporal_map50,
        s_occ.temporal_map50
    );

    // 3. Head-to-head comparison: OmniOracleEntry beats OracleDetectorTrackerEntry on nonlinear
    //    events, sustained_occlusion, and Object ACS (1.0 vs 0.0)!
    let cmp_breakout = evaluate_tracker_comparison(
        &mut OmniOracleEntry::new(),
        &mut OracleDetectorTrackerEntry::new(),
        &h2h_config("breakout"),
    )
    .unwrap();
    assert_eq!(cmp_breakout.omni.clean_map50, 1.0);
    assert_eq!(
        cmp_breakout.baseline.clean_map50, 1.0,
        "OracleDetectorTrackerEntry must populate clean_cache during step_rollout so clean_map50 == 1.0"
    );
    assert_eq!(cmp_breakout.delta.clean_map50, 0.0);
    assert_eq!(cmp_breakout.omni.object_acs_accuracy, Some(1.0));
    assert_eq!(cmp_breakout.baseline.object_acs_accuracy, Some(0.0));
    assert_eq!(cmp_breakout.delta.object_acs_accuracy, Some(1.0));
    assert!(
        cmp_breakout.omni.sustained_occlusion_map50 > cmp_breakout.baseline.sustained_occlusion_map50,
        "OmniOracleEntry ({:.3}) must beat OracleDetectorTrackerEntry ({:.3}) on sustained_occlusion",
        cmp_breakout.omni.sustained_occlusion_map50,
        cmp_breakout.baseline.sustained_occlusion_map50
    );
    assert!(
        cmp_breakout.omni.forecast_split.nonlinear_frames > 0,
        "breakout episodes must exercise nonlinear events (WALL_BOUNCE | COLLISION | BRICK_BREAK)"
    );
    assert!(
        cmp_breakout.omni.forecast_split.nonlinear_map50
            > cmp_breakout.baseline.forecast_split.nonlinear_map50,
        "OmniOracleEntry ({:.3}) must beat OracleDetectorTrackerEntry ({:.3}) on nonlinear event forecasts",
        cmp_breakout.omni.forecast_split.nonlinear_map50,
        cmp_breakout.baseline.forecast_split.nonlinear_map50
    );
    assert!(cmp_breakout.delta.nonlinear_forecast_map50 > 0.0);
    let omni_id = cmp_breakout.omni.tracking_identity.as_ref().expect("native omni tracks");
    let base_id = cmp_breakout.baseline.tracking_identity.as_ref().expect("native tracker tracks");
    assert_eq!(omni_id.id_switches, 0);
    assert!(omni_id.idf1 >= base_id.idf1);
    assert!(cmp_breakout.delta.idf1.is_some() && cmp_breakout.delta.id_switches.is_some());

    // Determinism check: identical results on repeated evaluation and across rayon thread counts.
    let cmp_repeat = evaluate_tracker_comparison(
        &mut OmniOracleEntry::new(),
        &mut OracleDetectorTrackerEntry::new(),
        &h2h_config("breakout"),
    )
    .unwrap();
    assert_eq!(cmp_breakout, cmp_repeat);

    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let cmp_t1 = pool1.install(|| {
        evaluate_tracker_comparison(
            &mut OmniOracleEntry::new(),
            &mut OracleDetectorTrackerEntry::new(),
            &h2h_config("arena"),
        )
        .unwrap()
    });
    let cmp_t4 = pool4.install(|| {
        evaluate_tracker_comparison(
            &mut OmniOracleEntry::new(),
            &mut OracleDetectorTrackerEntry::new(),
            &h2h_config("arena"),
        )
        .unwrap()
    });
    assert_eq!(cmp_t1, cmp_t4, "evaluate_tracker_comparison must be rayon-thread-count deterministic");

    // 4. ClosureFrameDetector + DetectorTrackerOmniEntry supports clean evaluation without panic.
    let det = ClosureFrameDetector::new(|_frame| {
        Ok((vec![Detection { bbox: Xyxy::new(10.0, 10.0, 24.0, 24.0), score: 0.9, class: 0 }], 0.1))
    });
    let mut closure_entry = DetectorTrackerOmniEntry::new("closure+bytetrack", det).with_coast_max_age(4);
    let tiny = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 4,
        forecast_horizons: vec![1, 2],
        stress_conditions: vec![("occlusion".into(), 2)],
        counterfactual_pairs: 2,
        seed: 3,
        ..OmniBenchConfig::default()
    };
    let rep = evaluate_omni_entry(&tiny, &mut closure_entry).unwrap();
    assert_eq!(rep.world.object_acs_accuracy, Some(0.0));
}

/// Wrapper around [`OmniOracleEntry`] emitting identical boxes while either preserving or permuting
/// native track IDs on every observed frame.
struct IdPerturbingOracleEntry {
    inner: OmniOracleEntry,
    scramble_ids: bool,
    step: u64,
}

impl IdPerturbingOracleEntry {
    fn new(scramble_ids: bool) -> Self {
        Self { inner: OmniOracleEntry::new(), scramble_ids, step: 0 }
    }
}

impl OmniEntry for IdPerturbingOracleEntry {
    fn name(&self) -> &str {
        if self.scramble_ids { "oracle-scrambled-ids" } else { "oracle-stable-ids" }
    }
    fn detect_static(&mut self, frame: &Image) -> BenchResult<(Vec<Detection>, f64)> {
        self.inner.detect_static(frame)
    }
    fn reset(&mut self, ctx: &WorldRolloutContext) -> BenchResult<()> {
        self.step = 0;
        self.inner.reset(ctx)
    }
    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> BenchResult<Vec<Detection>> {
        self.inner.step_observe(observed_frame, prev_action)
    }
    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> BenchResult<Option<Vec<TrackedDetection>>> {
        let Some(mut tracks) = self.inner.step_observe_tracked(observed_frame, prev_action)? else {
            return Ok(None);
        };
        if self.scramble_ids {
            let offset = self.step.wrapping_mul(10_000);
            for tr in &mut tracks {
                tr.track_id = tr.track_id.wrapping_add(offset);
            }
        }
        self.step += 1;
        Ok(Some(tracks))
    }
    fn step_rollout(&mut self, action: &Action) -> BenchResult<OmniStepOut> {
        self.inner.step_rollout(action)
    }
}

#[test]
fn native_identity_scoring_penalizes_swapped_ids_and_omits_box_only_entries() {
    let cfg = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [64, 64],
        episodes: 2,
        context_len: 3,
        horizon: 10,
        forecast_horizons: vec![1, 2],
        stress_conditions: vec![("sustained_occlusion".into(), 3)],
        counterfactual_pairs: 2,
        seed: 13,
        ..OmniBenchConfig::default()
    };

    // Identical boxes, different native track IDs -> different IDF1 and ID switches.
    let cmp_ids = evaluate_tracker_comparison(
        &mut IdPerturbingOracleEntry::new(false),
        &mut IdPerturbingOracleEntry::new(true),
        &cfg,
    )
    .unwrap();
    assert_eq!(cmp_ids.omni.sustained_occlusion_map50, cmp_ids.baseline.sustained_occlusion_map50);
    let stable = cmp_ids.omni.tracking_identity.as_ref().expect("stable native tracks");
    let scrambled = cmp_ids.baseline.tracking_identity.as_ref().expect("scrambled native tracks");
    assert_eq!(stable.id_switches, 0);
    assert!(scrambled.id_switches > 0, "per-frame ID churn must count ID switches");
    assert!(
        stable.idf1 > scrambled.idf1 + 0.3,
        "stable IDF1 ({:.3}) must substantially exceed scrambled IDF1 ({:.3}) on identical boxes",
        stable.idf1,
        scrambled.idf1
    );

    // Box-only entry (default step_observe_tracked -> None) must report `tracking_identity: None`.
    let cmp_box_only = evaluate_tracker_comparison(
        &mut OmniOracleEntry::new(),
        &mut StatelessOracleVisionEntry::new(),
        &cfg,
    )
    .unwrap();
    assert!(cmp_box_only.omni.tracking_identity.is_some());
    assert!(cmp_box_only.baseline.tracking_identity.is_none());
    assert!(cmp_box_only.delta.idf1.is_none());
    assert!(cmp_box_only.delta.id_switches.is_none());
    assert!(cmp_box_only.delta.post_occlusion_reid.is_none());
}

#[test]
fn sustained_occlusion_keeps_same_target_boxes_occluded_across_three_frame_burst() {
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let (frame, boxes) = (env.reset(77).frame, env.render_boxes());
    assert!(boxes.len() >= 2, "arena should render multiple entities");

    // Frames 0 and 4 are clean (5-frame cycle: t % 5 in 1..=3 is occluded).
    let f0 = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 0, 123).unwrap();
    let f4 = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 4, 123).unwrap();
    assert_eq!(f0.data, frame.data, "t=0 must be clean");
    assert_eq!(f4.data, frame.data, "t=4 must be clean");

    // Frames 1, 2, 3 are in the same 3-frame burst (burst_id = 0) and must black out the exact same boxes.
    let f1 = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 1, 123).unwrap();
    let f2 = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 2, 123).unwrap();
    let f3 = apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 3, 123).unwrap();
    assert_ne!(f1.data, frame.data, "t=1 must be occluded");
    assert_eq!(f1.data, f2.data, "burst frame t=2 must occlude the exact same target set as t=1");
    assert_eq!(f1.data, f3.data, "burst frame t=3 must occlude the exact same target set as t=1");
}
