//! Head-to-head tests comparing [`OmniOracleEntry`], [`OracleDetectorTrackerEntry`],
//! [`DetectorTrackerOmniEntry`], and [`StatelessOracleVisionEntry`] across alternating occlusion,
//! sustained occlusion, linear vs nonlinear event forecasts, Object ACS, and tracking identity.

use std::cell::Cell;
use std::rc::Rc;

use super::common::{WrapOmni, assert_thread_deterministic};
use folo_bench::omni::{
    ClosureFrameDetector, DetectorTrackerOmniEntry, OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig,
    OmniOracleEntry, OmniStressCondition, OracleDetectorTrackerEntry, StatelessOracleVisionEntry,
    apply_stress, evaluate_omni_entry, evaluate_tracker_comparison,
};
use folo_data::world::{EnvConfig, create_env};
use folo_vision::{Detection, Xyxy};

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
        seed: 7,
        ..OmniBenchConfig::default()
    }
}

fn id_perturbing_oracle(scramble_ids: bool) -> WrapOmni {
    let step = Rc::new(Cell::new(0u64));
    let (s_rst, s_trk) = (step.clone(), step.clone());
    WrapOmni::new(OmniOracleEntry::new())
        .with_name(if scramble_ids { "oracle-scrambled-ids" } else { "oracle-stable-ids" })
        .without_fork()
        .on_reset(move |inner, ctx| {
            s_rst.set(0);
            inner.reset(ctx)
        })
        .on_observe_tracked(move |inner, frame, prev| {
            let Some(mut tracks) = inner.step_observe_tracked(frame, prev)? else {
                return Ok(None);
            };
            if scramble_ids {
                let offset = s_trk.get().wrapping_mul(10_000);
                for tr in &mut tracks {
                    tr.track_id = tr.track_id.wrapping_add(offset);
                }
            }
            s_trk.set(s_trk.get() + 1);
            Ok(Some(tracks))
        })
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
    assert_eq!(s1, apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, 1, 99).unwrap());
    assert_ne!(s1.data, frame.data);

    // 2. OracleDetectorTrackerEntry beats StatelessOracleVisionEntry on alternating occlusion.
    let cfg_arena = h2h_config("arena");
    let stateless_rep = evaluate_omni_entry(&cfg_arena, &mut StatelessOracleVisionEntry::new()).unwrap();
    let tracker_rep = evaluate_omni_entry(&cfg_arena, &mut OracleDetectorTrackerEntry::new()).unwrap();

    let s_occ = stateless_rep.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    let t_occ = tracker_rep.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    assert_eq!(s_occ.recovery_delta_map50, Some(0.0));
    assert!(t_occ.recovery_delta_map50.unwrap() > 0.0, "got {t_occ:?}");
    assert!(t_occ.temporal_map50 > s_occ.temporal_map50);

    // 3. Head-to-head comparison: OmniOracleEntry beats OracleDetectorTrackerEntry on nonlinear
    //    events, sustained_occlusion, and Object ACS (1.0 vs 0.0).
    let cmp_breakout = evaluate_tracker_comparison(
        &mut OmniOracleEntry::new(),
        &mut OracleDetectorTrackerEntry::new(),
        &h2h_config("breakout"),
    )
    .unwrap();
    assert_eq!(
        (
            cmp_breakout.omni.clean_map50,
            cmp_breakout.baseline.clean_map50,
            cmp_breakout.delta.clean_map50,
            cmp_breakout.omni.object_acs_accuracy,
            cmp_breakout.baseline.object_acs_accuracy,
            cmp_breakout.delta.object_acs_accuracy,
        ),
        (1.0, 1.0, 0.0, Some(1.0), Some(0.0), Some(1.0))
    );
    assert!(cmp_breakout.omni.sustained_occlusion_map50 > cmp_breakout.baseline.sustained_occlusion_map50);
    assert!(cmp_breakout.omni.forecast_split.nonlinear_frames > 0);
    assert!(
        cmp_breakout.omni.forecast_split.nonlinear_map50
            > cmp_breakout.baseline.forecast_split.nonlinear_map50
    );
    assert!(cmp_breakout.delta.nonlinear_forecast_map50 > 0.0);
    let omni_id = cmp_breakout.omni.tracking_identity.as_ref().expect("native omni tracks");
    let base_id = cmp_breakout.baseline.tracking_identity.as_ref().expect("native tracker tracks");
    assert_eq!(omni_id.id_switches, 0);
    assert!(omni_id.idf1 >= base_id.idf1);
    assert!(cmp_breakout.delta.idf1.is_some() && cmp_breakout.delta.id_switches.is_some());

    // Determinism check: identical results on repeated evaluation and across rayon thread counts.
    assert_eq!(
        cmp_breakout,
        evaluate_tracker_comparison(
            &mut OmniOracleEntry::new(),
            &mut OracleDetectorTrackerEntry::new(),
            &h2h_config("breakout"),
        )
        .unwrap()
    );
    assert_thread_deterministic(&[4], &|| {
        evaluate_tracker_comparison(
            &mut OmniOracleEntry::new(),
            &mut OracleDetectorTrackerEntry::new(),
            &h2h_config("arena"),
        )
        .unwrap()
    });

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
    assert_eq!(evaluate_omni_entry(&tiny, &mut closure_entry).unwrap().world.object_acs_accuracy, Some(0.0));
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
    let cmp_ids =
        evaluate_tracker_comparison(&mut id_perturbing_oracle(false), &mut id_perturbing_oracle(true), &cfg)
            .unwrap();
    assert_eq!(cmp_ids.omni.sustained_occlusion_map50, cmp_ids.baseline.sustained_occlusion_map50);
    let stable = cmp_ids.omni.tracking_identity.as_ref().expect("stable native tracks");
    let scrambled = cmp_ids.baseline.tracking_identity.as_ref().expect("scrambled native tracks");
    assert_eq!(stable.id_switches, 0);
    assert!(scrambled.id_switches > 0, "per-frame ID churn must count ID switches");
    assert!(
        stable.idf1 > scrambled.idf1 + 0.3,
        "stable={:.3} vs scrambled={:.3}",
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
    assert_eq!(
        (cmp_box_only.delta.idf1, cmp_box_only.delta.id_switches, cmp_box_only.delta.post_occlusion_reid),
        (None, None, None)
    );
}

#[test]
fn sustained_occlusion_keeps_same_target_boxes_occluded_across_three_frame_burst() {
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let (frame, boxes) = (env.reset(77).frame, env.render_boxes());
    assert!(boxes.len() >= 2, "arena should render multiple entities");

    let at =
        |t| apply_stress(&frame, &boxes, OmniStressCondition::SustainedOcclusion, 3, t, 123).unwrap().data;
    assert_eq!(at(0), frame.data, "t=0 must be clean");
    assert_eq!(at(4), frame.data, "t=4 must be clean");

    let f1 = at(1);
    assert_ne!(f1, frame.data, "t=1 must be occluded");
    assert_eq!(f1, at(2), "burst frame t=2 must occlude the exact same target set as t=1");
    assert_eq!(f1, at(3), "burst frame t=3 must occlude the exact same target set as t=1");
}
