//! Integration tests for the Stochastic Ambiguity Testbed & Best-of-K / CRPS Benchmark
//! (`folo_bench::omni::multimodal`): strict properness proof, thread-count determinism,
//! scenario invariants, and untouched `OMNI_BENCH_ENGINE_VERSION == 1`.

use folo_bench::omni::{
    AmbiguousPrefixContext, AmbiguousScenario, CopyLastMultimodalEntry, ModeAverageBaselineEntry,
    MultimodalFutureBranch, MultimodalOmniEntry, MultimodalPrediction, OMNI_BENCH_ENGINE_VERSION,
    OMNI_MULTIMODAL_BENCH_VERSION, OmniMultimodalBenchConfig, OracleMultimodalEntry,
    evaluate_omni_multimodal, frame_boxes_to_detections,
};

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Pathological single-mode collapse entry that predicts mode 0 on all K branches (simulating
/// mode-dropping GAN / collapsed sampler behavior).
struct SingleModeCollapseEntry;

impl MultimodalOmniEntry for SingleModeCollapseEntry {
    fn name(&self) -> &str {
        "single-mode-collapse"
    }

    fn forecast_futures(
        &mut self,
        prefix: &AmbiguousPrefixContext,
        num_futures: usize,
        _sample_seed: u64,
    ) -> folo_bench::omni::Result<MultimodalPrediction> {
        let mode0 =
            prefix.scenario.realize_mode_with(prefix.prefix_seed, 0, prefix.resolution, prefix.horizon)?;
        let dets: Vec<_> =
            mode0.boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
        let branches = (0..num_futures)
            .map(|_| MultimodalFutureBranch { step_detections: dets.clone(), step_frames: None })
            .collect();
        Ok(MultimodalPrediction { branches, weights: None })
    }
}

#[test]
fn strict_properness_oracle_beats_mode_average_collapse_and_copy_last() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1, "existing 6-axis engine version must remain untouched");
    assert_eq!(OMNI_MULTIMODAL_BENCH_VERSION, 1);

    let cfg = OmniMultimodalBenchConfig {
        scenarios: vec![
            AmbiguousScenario::IntersectionFork { p_left: 0.5 },
            AmbiguousScenario::OccludedEmergence { p_left: 0.5 },
            AmbiguousScenario::StochasticOpponent { turn_prob: 0.6 },
        ],
        resolution: [64, 64],
        context_len: 4,
        horizon: 6,
        num_prefixes: 6,
        realizations_per_prefix: 24,
        num_futures: 8,
        mode_match_radius: 0.15,
        seed: 1337,
    };

    let oracle = evaluate_omni_multimodal(&cfg, &mut OracleMultimodalEntry::new()).unwrap();
    let mode_avg = evaluate_omni_multimodal(&cfg, &mut ModeAverageBaselineEntry::new()).unwrap();
    let copy_last = evaluate_omni_multimodal(&cfg, &mut CopyLastMultimodalEntry::new()).unwrap();
    let collapsed = evaluate_omni_multimodal(&cfg, &mut SingleModeCollapseEntry).unwrap();

    // Oracle achieves exact optimal bounds (within f32 Xyxy pixel round-trip precision).
    assert!(oracle.min_ade_k < 1e-6, "oracle min_ade_k = {}", oracle.min_ade_k);
    assert!(oracle.min_fde_k < 1e-6, "oracle min_fde_k = {}", oracle.min_fde_k);
    assert!((oracle.oracle_k_map50 - 1.0).abs() < 1e-6, "oracle_k_map50 = {}", oracle.oracle_k_map50);
    assert!((oracle.mode_coverage - 1.0).abs() < 1e-12, "oracle mode_coverage = {}", oracle.mode_coverage);
    assert!(oracle.mode_prob_brier < 1e-12, "oracle mode_prob_brier = {}", oracle.mode_prob_brier);
    assert!(
        (oracle.spread_skill_ratio.unwrap() - 1.0).abs() < 0.15,
        "oracle spread_skill_ratio should be near 1.0, got {:?}",
        oracle.spread_skill_ratio
    );

    // Strict properness: Oracle strictly beats ModeAverageBaselineEntry on EVERY primary metric
    // overall AND on every individual ambiguous scenario.
    assert!(oracle.crps_centroid < mode_avg.crps_centroid);
    assert!(oracle.min_fde_k < mode_avg.min_fde_k);
    assert!(oracle.oracle_k_map50 > mode_avg.oracle_k_map50);
    assert!(oracle.mode_coverage > mode_avg.mode_coverage);
    assert!(oracle.mode_prob_brier < mode_avg.mode_prob_brier);
    assert_eq!(mode_avg.spread_skill_ratio, Some(0.0));

    for (o_sc, m_sc) in oracle.scenarios.iter().zip(&mode_avg.scenarios) {
        assert_eq!(o_sc.scenario, m_sc.scenario);
        assert!(
            o_sc.crps_centroid < m_sc.crps_centroid - 0.05,
            "{}: oracle crps ({}) must strictly beat mode_avg ({})",
            o_sc.scenario,
            o_sc.crps_centroid,
            m_sc.crps_centroid
        );
        assert!(
            o_sc.min_fde_k < m_sc.min_fde_k - 0.10,
            "{}: oracle min_fde ({}) must strictly beat mode_avg ({})",
            o_sc.scenario,
            o_sc.min_fde_k,
            m_sc.min_fde_k
        );
        assert!(
            o_sc.oracle_k_map50 > m_sc.oracle_k_map50 + 0.15,
            "{}: oracle mAP50 ({}) must strictly beat mode_avg ({})",
            o_sc.scenario,
            o_sc.oracle_k_map50,
            m_sc.oracle_k_map50
        );
        assert!(
            o_sc.mode_coverage > m_sc.mode_coverage + 0.3,
            "{}: oracle mode_coverage ({}) must strictly beat mode_avg ({})",
            o_sc.scenario,
            o_sc.mode_coverage,
            m_sc.mode_coverage
        );
    }

    // Strict properness against single-mode collapse and copy-last baselines.
    assert!(oracle.crps_centroid < collapsed.crps_centroid - 0.05);
    assert!(oracle.mode_coverage > collapsed.mode_coverage + 0.3);
    assert!(oracle.mode_prob_brier < collapsed.mode_prob_brier - 0.1);
    assert!(oracle.crps_centroid < copy_last.crps_centroid - 0.1);
    assert!(oracle.min_fde_k < copy_last.min_fde_k - 0.1);
    assert!(oracle.oracle_k_map50 > copy_last.oracle_k_map50 + 0.1);
}

#[test]
fn multimodal_benchmark_is_deterministic_across_rayon_thread_counts() {
    let cfg = OmniMultimodalBenchConfig {
        num_prefixes: 4,
        realizations_per_prefix: 12,
        num_futures: 6,
        seed: 2026,
        ..OmniMultimodalBenchConfig::default()
    };

    let r1 = in_pool(1, &|| evaluate_omni_multimodal(&cfg, &mut OracleMultimodalEntry::new()).unwrap());
    let r2 = in_pool(2, &|| evaluate_omni_multimodal(&cfg, &mut OracleMultimodalEntry::new()).unwrap());
    let r4 = in_pool(4, &|| evaluate_omni_multimodal(&cfg, &mut OracleMultimodalEntry::new()).unwrap());

    assert_eq!(r1.fingerprint.len(), 32);
    assert_eq!(r1, r2);
    assert_eq!(r1, r4);
    assert_eq!(r1.fingerprint, r2.fingerprint);
    assert_eq!(r1.fingerprint, r4.fingerprint);

    let m1 = in_pool(1, &|| evaluate_omni_multimodal(&cfg, &mut ModeAverageBaselineEntry::new()).unwrap());
    let m3 = in_pool(3, &|| evaluate_omni_multimodal(&cfg, &mut ModeAverageBaselineEntry::new()).unwrap());
    assert_eq!(m1, m3);
    assert_ne!(r1.fingerprint, m1.fingerprint);
}

#[test]
fn scenario_prefixes_realizations_and_validation() {
    for sc in [
        AmbiguousScenario::IntersectionFork { p_left: 0.5 },
        AmbiguousScenario::OccludedEmergence { p_left: 0.3 },
        AmbiguousScenario::StochasticOpponent { turn_prob: 0.6 },
    ] {
        let probs = sc.true_mode_probs();
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);

        let prefix = sc.prefix_context(42).unwrap();
        assert_eq!(prefix.context_frames.len(), 4);
        assert_eq!(prefix.context_boxes.len(), 4);
        assert_eq!(prefix.actions.len(), 6);

        let mut counts = vec![0usize; probs.len()];
        for r in 0..64u64 {
            let gt = sc.sample_ground_truth_future(42, r).unwrap();
            assert_eq!(gt.frames.len(), 6);
            assert_eq!(gt.boxes.len(), 6);
            counts[gt.mode_index] += 1;
        }
        assert!(
            counts.iter().all(|&c| c > 0),
            "{}: expected every active mode to appear across 64 realizations, got {counts:?}",
            sc.name()
        );
    }

    // Config validation rejects invalid probabilities, zero budgets, horizon=0, and huge RGB budgets.
    assert!(AmbiguousScenario::IntersectionFork { p_left: -0.1 }.validate().is_err());
    assert!(AmbiguousScenario::OccludedEmergence { p_left: 1.1 }.validate().is_err());
    assert!(AmbiguousScenario::StochasticOpponent { turn_prob: f64::NAN }.validate().is_err());
    assert!(
        AmbiguousScenario::IntersectionFork { p_left: 0.5 }.realize_mode_with(1, 0, [64, 64], 0).is_err()
    );
    let bad_cfg = OmniMultimodalBenchConfig { num_futures: 0, ..OmniMultimodalBenchConfig::default() };
    assert!(evaluate_omni_multimodal(&bad_cfg, &mut OracleMultimodalEntry::new()).is_err());
    let oom_cfg = OmniMultimodalBenchConfig {
        resolution: [1024, 1024],
        context_len: 8,
        num_prefixes: 16,
        ..OmniMultimodalBenchConfig::default()
    };
    assert!(evaluate_omni_multimodal(&oom_cfg, &mut OracleMultimodalEntry::new()).is_err());
}

#[test]
fn review_regressions_nan_crps_zero_weight_iou_selection_and_spread_skill() {
    use folo_vision::{Detection, Xyxy};

    // 1. Malformed NaN coordinate/score detection in branch 0 + valid branch 1 must sanitize away
    //    the malformed detection instead of turning NaN into 0.0 CRPS.
    struct NanBranchEntry;
    impl MultimodalOmniEntry for NanBranchEntry {
        fn name(&self) -> &str {
            "nan-branch"
        }
        fn forecast_futures(
            &mut self,
            prefix: &AmbiguousPrefixContext,
            num_futures: usize,
            _sample_seed: u64,
        ) -> folo_bench::omni::Result<MultimodalPrediction> {
            assert_eq!(num_futures, 2);
            let m0 = prefix.scenario.realize_mode_with(
                prefix.prefix_seed,
                0,
                prefix.resolution,
                prefix.horizon,
            )?;
            let bad_dets: Vec<Vec<Detection>> = (0..prefix.horizon)
                .map(|_| {
                    vec![
                        Detection { bbox: Xyxy::new(f32::NAN, 10.0, 20.0, 20.0), score: 0.99, class: 0 },
                        Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: f32::NAN, class: 0 },
                    ]
                })
                .collect();
            let ok_dets: Vec<Vec<Detection>> =
                m0.boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
            Ok(MultimodalPrediction {
                branches: vec![
                    MultimodalFutureBranch { step_detections: bad_dets, step_frames: None },
                    MultimodalFutureBranch { step_detections: ok_dets, step_frames: None },
                ],
                weights: Some(vec![0.5, 0.5]),
            })
        }
    }
    let cfg_nan = OmniMultimodalBenchConfig {
        scenarios: vec![AmbiguousScenario::IntersectionFork { p_left: 0.5 }],
        num_prefixes: 2,
        realizations_per_prefix: 6,
        num_futures: 2,
        seed: 7,
        ..OmniMultimodalBenchConfig::default()
    };
    let nan_rep = evaluate_omni_multimodal(&cfg_nan, &mut NanBranchEntry).unwrap();
    assert!(nan_rep.crps_centroid.is_finite() && nan_rep.crps_centroid > 0.1);

    // 2. Zero-probability branch covering mode 1 must NOT inflate mode_coverage on a 50/50 fork.
    struct ZeroWeightModeEntry;
    impl MultimodalOmniEntry for ZeroWeightModeEntry {
        fn name(&self) -> &str {
            "zero-weight-mode"
        }
        fn forecast_futures(
            &mut self,
            prefix: &AmbiguousPrefixContext,
            _num_futures: usize,
            _sample_seed: u64,
        ) -> folo_bench::omni::Result<MultimodalPrediction> {
            let m0 = prefix.scenario.realize_mode_with(
                prefix.prefix_seed,
                0,
                prefix.resolution,
                prefix.horizon,
            )?;
            let m1 = prefix.scenario.realize_mode_with(
                prefix.prefix_seed,
                1,
                prefix.resolution,
                prefix.horizon,
            )?;
            let d0 = m0.boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
            let d1 = m1.boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
            Ok(MultimodalPrediction {
                branches: vec![
                    MultimodalFutureBranch { step_detections: d0, step_frames: None },
                    MultimodalFutureBranch { step_detections: d1, step_frames: None },
                ],
                weights: Some(vec![1.0, 0.0]),
            })
        }
    }
    let zw_rep = evaluate_omni_multimodal(&cfg_nan, &mut ZeroWeightModeEntry).unwrap();
    assert!(
        (zw_rep.mode_coverage - 0.5).abs() < 1e-12,
        "zero-weight branch must not count toward mode_coverage, got {}",
        zw_rep.mode_coverage
    );

    // 3. Undersized boxes with exact centroids (branch 0) vs exact boxes (branch 1): class-aware
    //    IoU selection must pick branch 1 and achieve oracle_k_map50 == 1.0.
    struct UndersizedTieEntry;
    impl MultimodalOmniEntry for UndersizedTieEntry {
        fn name(&self) -> &str {
            "undersized-tie"
        }
        fn forecast_futures(
            &mut self,
            prefix: &AmbiguousPrefixContext,
            _num_futures: usize,
            _sample_seed: u64,
        ) -> folo_bench::omni::Result<MultimodalPrediction> {
            let m0 = prefix.scenario.realize_mode_with(
                prefix.prefix_seed,
                0,
                prefix.resolution,
                prefix.horizon,
            )?;
            let exact: Vec<Vec<Detection>> =
                m0.boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
            let tiny: Vec<Vec<Detection>> = exact
                .iter()
                .map(|step| {
                    step.iter()
                        .map(|d| {
                            let cx = 0.5 * (d.bbox.x1 + d.bbox.x2);
                            let cy = 0.5 * (d.bbox.y1 + d.bbox.y2);
                            Detection {
                                bbox: Xyxy::new(cx - 0.5, cy - 0.5, cx + 0.5, cy + 0.5),
                                score: d.score,
                                class: d.class,
                            }
                        })
                        .collect()
                })
                .collect();
            Ok(MultimodalPrediction {
                branches: vec![
                    MultimodalFutureBranch { step_detections: tiny, step_frames: None },
                    MultimodalFutureBranch { step_detections: exact, step_frames: None },
                ],
                weights: None,
            })
        }
    }
    let cfg_det = OmniMultimodalBenchConfig {
        scenarios: vec![AmbiguousScenario::IntersectionFork { p_left: 1.0 }],
        num_prefixes: 2,
        realizations_per_prefix: 4,
        num_futures: 2,
        seed: 9,
        ..OmniMultimodalBenchConfig::default()
    };
    let tie_rep = evaluate_omni_multimodal(&cfg_det, &mut UndersizedTieEntry).unwrap();
    assert!(
        (tie_rep.oracle_k_map50 - 1.0).abs() < 1e-6,
        "oracle_k_map50 must pick exact-box branch over exact-centroid undersized branch, got {}",
        tie_rep.oracle_k_map50
    );

    // 4. Deterministic p_left = 1.0 with 80% exact + 20% empty must NOT report spread_skill = 1.0
    //    (consistent missingness gives ratio = 2.0), and exact deterministic match gives None.
    struct PartialMissingEntry {
        w_exact: f64,
    }
    impl MultimodalOmniEntry for PartialMissingEntry {
        fn name(&self) -> &str {
            "partial-missing"
        }
        fn forecast_futures(
            &mut self,
            prefix: &AmbiguousPrefixContext,
            _num_futures: usize,
            _sample_seed: u64,
        ) -> folo_bench::omni::Result<MultimodalPrediction> {
            let m0 = prefix.scenario.realize_mode_with(
                prefix.prefix_seed,
                0,
                prefix.resolution,
                prefix.horizon,
            )?;
            let exact: Vec<Vec<Detection>> =
                m0.boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
            let empty = vec![Vec::new(); prefix.horizon];
            Ok(MultimodalPrediction {
                branches: vec![
                    MultimodalFutureBranch { step_detections: exact, step_frames: None },
                    MultimodalFutureBranch { step_detections: empty, step_frames: None },
                ],
                weights: Some(vec![self.w_exact, 1.0 - self.w_exact]),
            })
        }
    }
    let pm_rep = evaluate_omni_multimodal(&cfg_det, &mut PartialMissingEntry { w_exact: 0.8 }).unwrap();
    let ratio = pm_rep.spread_skill_ratio.expect("missing branch yields nonzero RMSE");
    assert!((ratio - 2.0).abs() < 1e-6, "expected spread_skill_ratio == 2.0, got {ratio}");

    let exact_det_rep =
        evaluate_omni_multimodal(&cfg_det, &mut PartialMissingEntry { w_exact: 1.0 }).unwrap();
    assert_eq!(
        exact_det_rep.spread_skill_ratio, None,
        "zero-RMSE deterministic scenario must report spread_skill_ratio = None"
    );
}
