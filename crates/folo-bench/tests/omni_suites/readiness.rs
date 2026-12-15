//! Integration, separation, determinism, Kalman tracker, config validation, and JSON round-trip tests
//! for the unified 8-capability Omni real-world readiness suite (`folo_bench::omni::readiness`).

use folo_api::{OMNI_READINESS_ENGINE_VERSION, OmniRealWorldScorecard, ReadinessGrade};
use folo_bench::omni::{
    CopyLastOmniEntry, DEFAULT_OCCLUSION_GAPS, DEFAULT_READINESS_RESOLUTIONS, DetectorKalmanTrackerEntry,
    OMNI_BENCH_ENGINE_VERSION, OmniBenchError, OmniEntry, OmniOracleEntry, OmniReadinessConfig, OmniStepOut,
    StatelessOracleVisionEntry, apply_lighting_shift, evaluate_omni_readiness,
};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, EnvConfig, PolicyKind, create_env};
use folo_vision::Detection;

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

fn fast_cfg(env_name: &str) -> OmniReadinessConfig {
    OmniReadinessConfig {
        env_name: env_name.into(),
        resolution: [64, 64],
        resolutions: DEFAULT_READINESS_RESOLUTIONS.to_vec(),
        episodes: 2,
        context_len: 4,
        eval_steps: 4,
        occlusion_gaps: DEFAULT_OCCLUSION_GAPS.to_vec(),
        policy: PolicyKind::default(),
        seed: 7,
        continuous: false,
    }
}

/// Wrapper overriding reported wall-clock `detect_ms` to verify fingerprint timing isolation.
struct TimedWrapper<E> {
    inner: E,
    detect_ms: f64,
}

impl<E: OmniEntry> OmniEntry for TimedWrapper<E> {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
        let (dets, _) = self.inner.detect_static(frame)?;
        Ok((dets, self.detect_ms))
    }
    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
        self.inner.reset(ctx)
    }
    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> folo_bench::omni::Result<Vec<Detection>> {
        self.inner.step_observe(observed_frame, prev_action)
    }
    fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
        self.inner.step_rollout(action)
    }
}

#[test]
fn engine_versions_and_determinism_across_rayon_threads_and_detect_ms() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1, "existing 6-axis omni engine version must stay untouched");
    assert_eq!(OMNI_READINESS_ENGINE_VERSION, 1);

    let cfg = fast_cfg("arena");
    let run_tracker = || evaluate_omni_readiness(&cfg, &mut DetectorKalmanTrackerEntry::new()).unwrap();
    let (r1, r2, r4) = (in_pool(1, &run_tracker), in_pool(2, &run_tracker), in_pool(4, &run_tracker));
    assert_eq!((&r1, &r1), (&r2, &r4));
    assert_eq!(r1.engine_version, OMNI_READINESS_ENGINE_VERSION);
    assert_eq!(r1.capabilities.len(), 8);
    assert_eq!(r1.fingerprint.len(), 32);
    assert!(r1.is_finite());

    // JSON round-trip preserves exact scorecard.
    let back: OmniRealWorldScorecard = serde_json::from_str(&serde_json::to_string(&r1).unwrap()).unwrap();
    assert_eq!(back, r1);

    // Wall-clock `detect_ms` must NOT alter the deterministic 128-bit fingerprint.
    let mut slow = TimedWrapper { inner: DetectorKalmanTrackerEntry::new(), detect_ms: 42.5 };
    let r_slow = evaluate_omni_readiness(&cfg, &mut slow).unwrap();
    assert_eq!(r_slow.fingerprint, r1.fingerprint);
    assert_ne!(r_slow.resolution_scaling[0].2, r1.resolution_scaling[0].2);
    assert_eq!(r_slow.resolution_scaling[0].2, 42.5);
}

#[test]
fn tracker_beats_stateless_and_oracle_sets_upper_bound() {
    let cfg = fast_cfg("arena");
    let oracle = evaluate_omni_readiness(&cfg, &mut OmniOracleEntry::new()).unwrap();
    let tracker = evaluate_omni_readiness(&cfg, &mut DetectorKalmanTrackerEntry::new()).unwrap();
    let stateless = evaluate_omni_readiness(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    let copy = evaluate_omni_readiness(&cfg, &mut CopyLastOmniEntry::new()).unwrap();

    // Oracle upper bounds on clean detection, lighting shift, sustained blackout occlusion, and scaling.
    assert_eq!(oracle.unseen_lighting_retention, 1.0);
    assert_eq!(oracle.sustained_occlusion_map50, vec![(1, 1.0), (4, 1.0), (8, 1.0), (16, 1.0)]);
    assert!(oracle.resolution_scaling.iter().all(|&(_, m, _)| m == 1.0));
    assert!(
        oracle.vs_tracker_delta_map50 > 0.0,
        "oracle must beat constant-velocity tracker on sustained occlusion, got {}",
        oracle.vs_tracker_delta_map50
    );
    assert_eq!(
        oracle.capabilities.iter().find(|c| c.capability == "sustained_occlusion").unwrap().grade,
        ReadinessGrade::Ready
    );

    // Constant-velocity Kalman tracker decisively beats stateless detector under full-frame blackouts.
    let tracker_occ_mean: f64 = tracker.sustained_occlusion_map50.iter().map(|(_, m)| *m).sum::<f64>()
        / tracker.sustained_occlusion_map50.len() as f64;
    let stateless_occ_mean: f64 = stateless.sustained_occlusion_map50.iter().map(|(_, m)| *m).sum::<f64>()
        / stateless.sustained_occlusion_map50.len() as f64;
    assert_eq!(stateless_occ_mean, 0.0, "stateless detector must get 0.0 under full-frame blackout");
    assert!(
        tracker_occ_mean > 0.15,
        "Kalman tracker should preserve boxes during blackout coasting, got {tracker_occ_mean} ({:?})",
        tracker.sustained_occlusion_map50
    );
    assert!(
        tracker.sustained_occlusion_map50[0].1 > stateless.sustained_occlusion_map50[0].1,
        "tracker must beat stateless at gap=1"
    );
    assert_eq!(tracker.vs_tracker_delta_map50, 0.0, "tracker evaluated against itself must have 0.0 delta");
    assert!(
        stateless.vs_tracker_delta_map50 < 0.0,
        "stateless detector must underperform tracker ({})",
        stateless.vs_tracker_delta_map50
    );

    // Every capability score with both baseline_metric and delta must satisfy `delta == primary - baseline`.
    for sc in [&oracle, &tracker, &stateless, &copy] {
        for cap in &sc.capabilities {
            if let (Some(base), Some(delta)) = (cap.baseline_metric, cap.delta) {
                assert!(
                    (delta - (cap.primary_metric - base)).abs() < 1e-12,
                    "{} / {}: delta={delta} != primary({}) - baseline({base})",
                    sc.entry_name,
                    cap.capability,
                    cap.primary_metric
                );
            }
        }
    }

    // Stateless detector cannot suffer scene-cut drift and sees clean passive frames cleanly.
    assert_eq!(stateless.scene_cut_drop_map50, 0.0, "stateless detector must have 0.0 scene-cut drop");
    assert_eq!(
        stateless.capabilities.iter().find(|c| c.capability == "passive_observation").unwrap().primary_metric,
        1.0,
        "stateless detector must score 1.0 on passive observation"
    );

    // Copy-last lower bound.
    assert_eq!(copy.unseen_lighting_retention, 0.0);
    assert!(copy.sustained_occlusion_map50.iter().all(|&(_, m)| m == 0.0));
    assert_eq!(copy.passive_action_free_map50, 0.0);
    assert!(copy.vs_tracker_delta_map50 < 0.0);
    assert_eq!(
        copy.capabilities.iter().find(|c| c.capability == "vs_detector_tracker").unwrap().grade,
        ReadinessGrade::Weak
    );
}

#[test]
fn passive_probe_strips_actions_resolution_is_order_independent_and_tracker_sanitizes_malformed_boxes() {
    // 1. Recording entry verifies passive resets receive empty `context_actions` and `prefix_actions`.
    struct RecordingEntry {
        inner: StatelessOracleVisionEntry,
        passive_resets_with_actions: usize,
        saw_passive_reset: bool,
        last_was_empty_actions: bool,
    }
    impl OmniEntry for RecordingEntry {
        fn name(&self) -> &str {
            "recording"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.inner.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.last_was_empty_actions = ctx.context_actions.is_empty() && ctx.prefix_actions.is_empty();
            if self.last_was_empty_actions {
                self.saw_passive_reset = true;
            }
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            if prev_action.is_none() && !self.last_was_empty_actions {
                // Scene-cut uses Some(action) warmup then None on the cut frame; passive observation
                // must have received empty actions on reset.
            }
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            if !self.last_was_empty_actions {
                self.passive_resets_with_actions += 1;
            }
            self.inner.step_rollout(action)
        }
    }
    let cfg = fast_cfg("arena");
    let mut rec = RecordingEntry {
        inner: StatelessOracleVisionEntry::new(),
        passive_resets_with_actions: 0,
        saw_passive_reset: false,
        last_was_empty_actions: false,
    };
    let _ = evaluate_omni_readiness(&cfg, &mut rec).unwrap();
    assert!(rec.saw_passive_reset, "passive probe must invoke reset with empty action histories");
    assert_eq!(
        rec.passive_resets_with_actions, 0,
        "passive forecast must never see privileged context_actions or prefix_actions"
    );

    // 2. Paired resolution sweep is order-independent, and a 1-resolution sweep grades NotEvaluated.
    let mut rev_cfg = fast_cfg("arena");
    rev_cfg.resolutions.reverse();
    let fwd = evaluate_omni_readiness(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    let rev = evaluate_omni_readiness(&rev_cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    assert_eq!(fwd.resolution_scaling[0].0, rev.resolution_scaling[1].0);
    assert_eq!(fwd.resolution_scaling[0].1, rev.resolution_scaling[1].1);
    assert_eq!(fwd.resolution_scaling[1].0, rev.resolution_scaling[0].0);
    assert_eq!(fwd.resolution_scaling[1].1, rev.resolution_scaling[0].1);

    let single_res_cfg = OmniReadinessConfig { resolutions: vec![[64, 64]], ..fast_cfg("arena") };
    let single = evaluate_omni_readiness(&single_res_cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    assert_eq!(
        single.capabilities.iter().find(|c| c.capability == "resolution_scaling").unwrap().grade,
        ReadinessGrade::NotEvaluated
    );

    // 3. DetectorKalmanTrackerEntry survives NaN / Inf / inverted detections and invalid config without panic.
    struct MalformedDetector(usize);
    impl OmniEntry for MalformedDetector {
        fn name(&self) -> &str {
            "malformed"
        }
        fn detect_static(&mut self, _frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            Ok((
                vec![Detection { bbox: folo_vision::Xyxy::new(5.0, 5.0, 25.0, 25.0), score: 0.9, class: 0 }],
                0.1,
            ))
        }
        fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.0 = 0;
            Ok(())
        }
        fn step_observe(
            &mut self,
            _observed_frame: &Image,
            _prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.0 += 1;
            Ok(vec![
                Detection { bbox: folo_vision::Xyxy::new(f32::NAN, 10.0, 20.0, 20.0), score: 0.95, class: 0 },
                Detection {
                    bbox: folo_vision::Xyxy::new(5.0, 5.0, f32::INFINITY, 25.0),
                    score: 0.9,
                    class: 0,
                },
                Detection { bbox: folo_vision::Xyxy::new(5.0, 5.0, 25.0, 25.0), score: f32::NAN, class: 0 },
                Detection { bbox: folo_vision::Xyxy::new(30.0, 30.0, 10.0, 10.0), score: 0.8, class: 0 },
            ])
        }
        fn step_rollout(&mut self, _action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            Ok(OmniStepOut {
                frame: None,
                detections: Vec::new(),
                anticipated_detections: Vec::new(),
                reward: None,
                done: None,
                predicted_action: None,
                step_ms: 0.1,
            })
        }
    }
    let bad_kcfg = folo_bench::omni::KalmanTrackerConfig {
        iou_threshold: f32::NAN,
        max_age: 5,
        score_decay: -2.0,
        size_vel_damping: 2.5,
        pos_q: -1.0,
        vel_q: f64::INFINITY,
        meas_r: 0.0,
    };
    let mut tracker = DetectorKalmanTrackerEntry::wrapping("sanitized", Box::new(MalformedDetector(0)))
        .with_config(bad_kcfg);
    let rep = evaluate_omni_readiness(&fast_cfg("arena"), &mut tracker).unwrap();
    assert!(rep.is_finite());
}

#[test]
fn lighting_shift_and_config_validation() {
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let frame = env.reset(19).frame;
    for v in 0..3 {
        let a = apply_lighting_shift(&frame, v);
        let b = apply_lighting_shift(&frame, v);
        assert_eq!(a, b);
        assert_ne!(a.data, frame.data);
    }

    let base = fast_cfg("arena");
    let bad_configs = [
        OmniReadinessConfig { env_name: "not_an_env".into(), ..base.clone() },
        OmniReadinessConfig { resolution: [16, 64], ..base.clone() },
        OmniReadinessConfig { resolutions: vec![], ..base.clone() },
        OmniReadinessConfig { resolutions: vec![[64, 64], [64, 64]], ..base.clone() },
        OmniReadinessConfig { resolutions: vec![[16, 16]], ..base.clone() },
        OmniReadinessConfig { episodes: 0, ..base.clone() },
        OmniReadinessConfig { context_len: 0, ..base.clone() },
        OmniReadinessConfig { eval_steps: 0, ..base.clone() },
        OmniReadinessConfig { occlusion_gaps: vec![], ..base.clone() },
        OmniReadinessConfig { occlusion_gaps: vec![0, 4], ..base.clone() },
        OmniReadinessConfig { occlusion_gaps: vec![4, 4], ..base.clone() },
        OmniReadinessConfig { occlusion_gaps: vec![300], ..base.clone() },
        OmniReadinessConfig { policy: PolicyKind::Random { sticky_prob: 1.5 }, ..base.clone() },
        OmniReadinessConfig { env_name: "snake".into(), continuous: true, ..base.clone() },
        // Exceeds 512 MiB RGB working-set budget.
        OmniReadinessConfig {
            resolution: [1024, 1024],
            resolutions: vec![[1024, 1024]],
            episodes: 20,
            eval_steps: 20,
            ..base.clone()
        },
    ];
    let mut oracle = OmniOracleEntry::new();
    for bad in bad_configs {
        assert!(
            matches!(evaluate_omni_readiness(&bad, &mut oracle), Err(OmniBenchError::Config(_))),
            "{bad:?}"
        );
    }
}
