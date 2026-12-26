//! Integration, separation, determinism, Kalman tracker, config validation, and JSON round-trip tests
//! for the unified 8-capability Omni real-world readiness suite (`folo_bench::omni::readiness`).

use std::cell::Cell;
use std::rc::Rc;

use super::common::{
    WrapOmni, assert_close_f64, assert_json_roundtrip, assert_omni_config_err, assert_thread_deterministic,
};
use folo_api::{CapabilityScore, OMNI_READINESS_ENGINE_VERSION, OmniRealWorldScorecard, ReadinessGrade};
use folo_bench::omni::{
    CopyLastOmniEntry, DetectorKalmanTrackerEntry, KalmanTrackerConfig, OMNI_BENCH_ENGINE_VERSION,
    OmniOracleEntry, OmniReadinessConfig, OmniStepOut, StatelessOracleVisionEntry, apply_lighting_shift,
    evaluate_omni_readiness,
};
use folo_data::world::{EnvConfig, PolicyKind, create_env};
use folo_vision::{Detection, Xyxy};

fn fast_cfg(env_name: &str) -> OmniReadinessConfig {
    OmniReadinessConfig {
        env_name: env_name.into(),
        episodes: 2,
        eval_steps: 4,
        seed: 7,
        ..OmniReadinessConfig::default()
    }
}

fn cap_of<'a>(sc: &'a OmniRealWorldScorecard, name: &str) -> &'a CapabilityScore {
    sc.capabilities.iter().find(|c| c.capability == name).unwrap()
}

#[test]
fn engine_versions_and_determinism_across_rayon_threads_and_detect_ms() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1, "existing 6-axis omni engine version must stay untouched");
    assert_eq!(OMNI_READINESS_ENGINE_VERSION, 1);

    let cfg = fast_cfg("arena");
    let r1 = assert_thread_deterministic(&[2, 4], &|| {
        evaluate_omni_readiness(&cfg, &mut DetectorKalmanTrackerEntry::new()).unwrap()
    });
    assert_eq!(
        (r1.engine_version, r1.capabilities.len(), r1.fingerprint.len()),
        (OMNI_READINESS_ENGINE_VERSION, 8, 32)
    );
    assert!(r1.is_finite());
    assert_json_roundtrip(&r1);

    // Wall-clock `detect_ms` must NOT alter the deterministic 128-bit fingerprint.
    let mut slow = WrapOmni::new(DetectorKalmanTrackerEntry::new()).without_fork().with_detect_ms(42.5);
    let r_slow = evaluate_omni_readiness(&cfg, &mut slow).unwrap();
    assert_eq!((r_slow.fingerprint, r_slow.resolution_scaling[0].2), (r1.fingerprint, 42.5));
    assert_ne!(r_slow.resolution_scaling[0].2, r1.resolution_scaling[0].2);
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
    assert_eq!(cap_of(&oracle, "sustained_occlusion").grade, ReadinessGrade::Ready);

    // Constant-velocity Kalman tracker decisively beats stateless detector under full-frame blackouts.
    let occ_mean = |sc: &OmniRealWorldScorecard| {
        sc.sustained_occlusion_map50.iter().map(|(_, m)| *m).sum::<f64>()
            / sc.sustained_occlusion_map50.len() as f64
    };
    let (tracker_occ_mean, stateless_occ_mean) = (occ_mean(&tracker), occ_mean(&stateless));
    assert_eq!(stateless_occ_mean, 0.0, "stateless detector must get 0.0 under full-frame blackout");
    assert!(
        tracker_occ_mean > 0.15,
        "Kalman tracker should preserve boxes during blackout coasting, got {tracker_occ_mean} ({:?})",
        tracker.sustained_occlusion_map50
    );
    assert!(tracker.sustained_occlusion_map50[0].1 > stateless.sustained_occlusion_map50[0].1);
    assert_eq!(tracker.vs_tracker_delta_map50, 0.0, "tracker evaluated against itself must have 0.0 delta");
    assert!(stateless.vs_tracker_delta_map50 < 0.0);

    // Every capability score with both baseline_metric and delta must satisfy `delta == primary - baseline`.
    for sc in [&oracle, &tracker, &stateless, &copy] {
        for cap in &sc.capabilities {
            if let (Some(base), Some(delta)) = (cap.baseline_metric, cap.delta) {
                assert_close_f64(
                    delta,
                    cap.primary_metric - base,
                    1e-12,
                    &format!("{} / {}", sc.entry_name, cap.capability),
                );
            }
        }
    }

    // Stateless detector cannot suffer scene-cut drift and sees clean passive frames cleanly.
    assert_eq!(stateless.scene_cut_drop_map50, 0.0, "stateless detector must have 0.0 scene-cut drop");
    assert_eq!(cap_of(&stateless, "passive_observation").primary_metric, 1.0);

    // Copy-last lower bound.
    assert_eq!((copy.unseen_lighting_retention, copy.passive_action_free_map50), (0.0, 0.0));
    assert!(copy.sustained_occlusion_map50.iter().all(|&(_, m)| m == 0.0));
    assert!(copy.vs_tracker_delta_map50 < 0.0);
    assert_eq!(cap_of(&copy, "vs_detector_tracker").grade, ReadinessGrade::Weak);
}

#[test]
fn passive_probe_strips_actions_resolution_is_order_independent_and_tracker_sanitizes_malformed_boxes() {
    // 1. Recording entry verifies passive resets receive empty `context_actions` and `prefix_actions`.
    let passive_resets_with_actions = Rc::new(Cell::new(0usize));
    let saw_passive_reset = Rc::new(Cell::new(false));
    let last_empty = Rc::new(Cell::new(false));
    let (pr_roll, sp_rst, le_rst, le_roll) = (
        passive_resets_with_actions.clone(),
        saw_passive_reset.clone(),
        last_empty.clone(),
        last_empty.clone(),
    );
    let mut rec = WrapOmni::new(StatelessOracleVisionEntry::new())
        .with_name("recording")
        .without_fork()
        .on_reset(move |inner, ctx| {
            let empty = ctx.context_actions.is_empty() && ctx.prefix_actions.is_empty();
            le_rst.set(empty);
            if empty {
                sp_rst.set(true);
            }
            inner.reset(ctx)
        })
        .on_rollout(move |inner, action| {
            if !le_roll.get() {
                pr_roll.set(pr_roll.get() + 1);
            }
            inner.step_rollout(action)
        });
    let cfg = fast_cfg("arena");
    let _ = evaluate_omni_readiness(&cfg, &mut rec).unwrap();
    assert!(saw_passive_reset.get(), "passive probe must invoke reset with empty action histories");
    assert_eq!(passive_resets_with_actions.get(), 0, "passive forecast must never see privileged actions");

    // 2. Paired resolution sweep is order-independent, and a 1-resolution sweep grades NotEvaluated.
    let mut rev_cfg = fast_cfg("arena");
    rev_cfg.resolutions.reverse();
    let fwd = evaluate_omni_readiness(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    let rev = evaluate_omni_readiness(&rev_cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    assert_eq!(
        (
            fwd.resolution_scaling[0].0,
            fwd.resolution_scaling[0].1,
            fwd.resolution_scaling[1].0,
            fwd.resolution_scaling[1].1
        ),
        (
            rev.resolution_scaling[1].0,
            rev.resolution_scaling[1].1,
            rev.resolution_scaling[0].0,
            rev.resolution_scaling[0].1
        )
    );

    let single_res_cfg = OmniReadinessConfig { resolutions: vec![[64, 64]], ..fast_cfg("arena") };
    let single = evaluate_omni_readiness(&single_res_cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    assert_eq!(cap_of(&single, "resolution_scaling").grade, ReadinessGrade::NotEvaluated);

    // 3. DetectorKalmanTrackerEntry survives NaN / Inf / inverted detections and invalid config without panic.
    let malformed = WrapOmni::new(CopyLastOmniEntry::named("malformed"))
        .without_fork()
        .on_detect(|_, _| {
            Ok((vec![Detection { bbox: Xyxy::new(5.0, 5.0, 25.0, 25.0), score: 0.9, class: 0 }], 0.1))
        })
        .on_reset(|_, _| Ok(()))
        .on_observe(|_, _, _| {
            Ok(vec![
                Detection { bbox: Xyxy::new(f32::NAN, 10.0, 20.0, 20.0), score: 0.95, class: 0 },
                Detection { bbox: Xyxy::new(5.0, 5.0, f32::INFINITY, 25.0), score: 0.9, class: 0 },
                Detection { bbox: Xyxy::new(5.0, 5.0, 25.0, 25.0), score: f32::NAN, class: 0 },
                Detection { bbox: Xyxy::new(30.0, 30.0, 10.0, 10.0), score: 0.8, class: 0 },
            ])
        })
        .on_rollout(|_, _| {
            Ok(OmniStepOut {
                frame: None,
                detections: Vec::new(),
                anticipated_detections: Vec::new(),
                reward: None,
                done: None,
                predicted_action: None,
                step_ms: 0.1,
            })
        });
    let bad_kcfg = KalmanTrackerConfig {
        iou_threshold: f32::NAN,
        max_age: 5,
        score_decay: -2.0,
        size_vel_damping: 2.5,
        pos_q: -1.0,
        vel_q: f64::INFINITY,
        meas_r: 0.0,
    };
    let mut tracker =
        DetectorKalmanTrackerEntry::wrapping("sanitized", Box::new(malformed)).with_config(bad_kcfg);
    assert!(evaluate_omni_readiness(&fast_cfg("arena"), &mut tracker).unwrap().is_finite());
}

#[test]
fn lighting_shift_and_config_validation() {
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let frame = env.reset(19).frame;
    for v in 0..3 {
        let a = apply_lighting_shift(&frame, v);
        assert_eq!(a, apply_lighting_shift(&frame, v));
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
        assert_omni_config_err(evaluate_omni_readiness(&bad, &mut oracle), &format!("{bad:?}"));
    }
}
