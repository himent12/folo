//! Integration tests for `folo_omni::uncertainty`:
//! default bit-identical parity, blackout vs. prior-mismatch gating (CPU + GPU planned),
//! stale-prior abstention in `OmniReflexRunner`, ensemble dispersion & BALD MI,
//! calibration / conformal / horizon decay / DFL box uncertainty, and `.folo` round-trips.

use folo_vision::decode::make_anchors;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;

use crate::common::{prelude::*, *};

fn make_unc_model(seed: u64, with_rd: bool) -> FoloOmniModel {
    let m = new_perturbed_model(
        tiny_disc_cfg([32, 32], 3, 2, 4).with_reward_done(with_rd).with_memory_channels(4),
        seed,
    );
    m.eval();
    m
}

fn set_gate_gammas(gate: &PredictiveFusionGate, std: f32, rng: &mut Rng) {
    let _ng = no_grad();
    for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
        g.copy_from(&Tensor::randn(g.dims(), 0.0, std, rng)).unwrap();
    }
}

#[test]
fn gate_telemetry_blackout_vs_mismatch_and_reflex_staleness() {
    let mut rng = Rng::seed(7001);
    let spec = OmniScale::TinyTest.spec();
    let gate = PredictiveFusionGate::new(spec.neck, &mut rng).unwrap();
    set_gate_gammas(&gate, 0.35, &mut rng);
    let neck = OmniNeckFeatures {
        n2: None,
        n3: randn([1, spec.neck[0], 4, 4], 1.0, &mut rng),
        n4: randn([1, spec.neck[1], 2, 2], 1.0, &mut rng),
        n5: randn([1, spec.neck[2], 1, 1], 1.0, &mut rng),
    };
    let prior = make_future_pyramid(1, 32, 32, 1.0, &mut rng);
    folo_core::with_no_grad(|| {
        let ref_out = gate.forward(&neck, &prior).unwrap();
        let (t_none, tele) = gate.forward_with_telemetry(&neck, &prior, None).unwrap();
        let (t_zero, _) = gate.forward_with_telemetry(&neck, &prior, Some(0.0)).unwrap();
        assert_eq!(tele.dims(), [1, 9]);
        assert_pairs_bits_eq(&[(&t_none.n3, &ref_out.n3, "none n3"), (&t_zero.n3, &neck.n3, "zero n3")]);
    });

    // Blackout stays open; clean prior mismatch abstains; soft_attenuate scales smoothly.
    let policy_hard = FusionReliabilityPolicy::enabled_default()
        .with_max_surprise_rel(1.0)
        .with_min_obs_energy_ratio(0.25)
        .with_soft_attenuate(false);
    let (u_bo, s_bo) =
        compute_surprise_and_gating([0.8; 3], [0.05; 3], [0.5; 3], Some([1.0; 3]), Some(0.02), &policy_hard);
    let (u_ood, s_ood) =
        compute_surprise_and_gating([2.5; 3], [1.0; 3], [0.5; 3], Some([1.0; 3]), Some(1.0), &policy_hard);
    let (u_mid, s_mid) = compute_surprise_and_gating(
        [0.75; 3],
        [1.0; 3],
        [0.5; 3],
        Some([1.0; 3]),
        Some(1.0),
        &policy_hard.with_soft_attenuate(true),
    );
    assert!(
        !u_bo.abstained_prior
            && s_bo == 1.0
            && u_ood.abstained_prior
            && u_ood.ood_flagged
            && s_ood == 0.0
            && !u_mid.abstained_prior
            && s_mid > 0.0
            && s_mid < 1.0
    );

    // End-to-end TemporalDetectEngine: blackout vs mismatch abstention + NaN telemetry guard.
    let model = make_unc_model(7101, false);
    set_gate_gammas(model.predictive_gate.as_ref().unwrap(), 1.5, &mut Rng::seed(7102));
    let nms = permissive_nms();
    let mut eng =
        td_eng(clone_w(&model), &nms, 0.25).with_emit_anticipated(false).with_reliability_policy(policy_hard);
    let mut eng_raw =
        td_eng(clone_w(&model), &nms, 0.25).with_emit_anticipated(false).with_predictive_fusion(false);
    let (clean0, clean1, blackout) =
        (make_test_image(32, 32, 1), make_test_image(32, 32, 2), black_image(32, 32));
    let _ = (eng.reset(&clean0, 7).unwrap(), eng_raw.reset(&clean0, 7).unwrap());
    let big_prior = make_future_pyramid(1, 32, 32, 8.0, &mut Rng::seed(7103));
    eng.set_pending_prior(Some(big_prior.clone()));
    let out_bo = eng.detect_next(&blackout, None).unwrap();
    assert!(out_bo.used_prior && !out_bo.uncertainty.as_ref().unwrap().abstained_prior);
    eng_raw.detect_next(&blackout, None).unwrap();
    eng.set_pending_prior(Some(big_prior));
    let (out_mm, out_raw) =
        (eng.detect_next(&clean1, None).unwrap(), eng_raw.detect_next(&clean1, None).unwrap());
    assert!(!out_mm.used_prior && out_mm.uncertainty.as_ref().unwrap().ood_flagged);
    assert_detections_bits_eq(&out_mm.detections, &out_raw.detections, "abstained == raw");

    let mut tracker = SurpriseTracker::new();
    tracker.seed_from_obs_and_frame([1.0; 3], Some(0.5));
    let (u_nan, s_nan) = tracker
        .evaluate_and_update(&[f32::NAN, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5], &policy_hard, Some(0.5))
        .unwrap();
    assert!(u_nan.abstained_prior && s_nan == 0.0 && u_nan.reliability == 0.0);

    // OmniReflexRunner stale-prior abstention & refresh.
    let policy_age =
        FusionReliabilityPolicy::enabled_default().with_max_prior_age(2).with_max_surprise_rel(1e5);
    let mut runner = OmniReflexRunner::new(nms, 0.25).unwrap().with_reliability_policy(policy_age);
    let fresh_p = make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(7202));
    runner.set_world_prior(Some(fresh_p.clone()), None);
    for i in 0..=2u8 {
        assert!(runner.step(&model, None, &make_test_image(32, 32, i)).unwrap().used_prior);
    }
    let stale = runner.step(&model, None, &make_test_image(32, 32, 9)).unwrap();
    assert!(!stale.used_prior && stale.uncertainty.as_ref().unwrap().abstained_prior);
    runner.set_world_prior(Some(fresh_p), None);
    assert!(runner.step(&model, None, &make_test_image(32, 32, 10)).unwrap().used_prior);
}

#[test]
fn ensemble_calibration_conformal_dfl_and_folo_roundtrip() {
    // 1. Flow ensemble dispersion & BALD MI (deterministic vs stochastic).
    let model = make_unc_model(7301, true);
    let mut rng = Rng::seed(7302);
    let (ctx, act, mem) =
        (randn([1, 6, 32, 32], 0.5, &mut rng), t_u32(&[1, 2], [1, 2]), randn([1, 4, 4, 4], 0.25, &mut rng));
    let run_ens = |det: bool| {
        folo_core::with_no_grad(|| {
            sample_next_frame_omni_ensemble(
                &model,
                &ctx,
                &act,
                Some(&mem),
                None,
                &sample_euler(2, det),
                4,
                99,
                true,
            )
            .unwrap()
        })
    };
    let (det_o, st_o) = (run_ens(true), run_ens(false));
    assert_eq!(
        (det_o.flow_dispersion, det_o.future_feat_dispersion, det_o.done_bald_mi),
        (0.0, Some(0.0), Some(0.0))
    );
    assert!(
        st_o.flow_dispersion > 0.0
            && st_o.future_feat_dispersion.unwrap() > 0.0
            && st_o.done_bald_mi.unwrap() >= 0.0
    );
    let (p_split, h_split, mi_split) = binary_entropy_and_bald_mi(&[0.01, 0.99, 0.01, 0.99]).unwrap();
    assert!((p_split - 0.5).abs() < 1e-6 && h_split > 0.69 && mi_split > 0.60);

    // 2. Temperature scaling, horizon decay, conformal quantiles, DFL box uncertainty & .folo round-trip.
    let logits: Vec<f32> = (0..200).map(|i| if i % 2 == 0 { 5.0 } else { -5.0 }).collect();
    let labels: Vec<bool> = (0..200).map(|i| (i % 2 == 0) ^ (i % 5 == 0)).collect();
    let t_fit = fit_temperature_binary(&logits, &labels).unwrap();
    assert!(
        t_fit > 1.5
            && binary_nll_at_temperature(&logits, &labels, t_fit).unwrap()
                < binary_nll_at_temperature(&logits, &labels, 1.0).unwrap() - 0.3
    );

    let fit_lam = fit_horizon_decay(
        &[1, 2, 3, 4, 5, 6],
        &(1..=6).map(|h| 0.92 * (-0.35 * (h - 1) as f32).exp()).collect::<Vec<_>>(),
    )
    .unwrap();
    assert!((fit_lam - 0.35).abs() < 1e-3);
    assert_eq!(fit_conformal_threshold(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 0.1).unwrap(), 0.9);
    assert!(fit_conformal_threshold(&[2.5], 0.1).is_err());

    let cal = OmniCalibration {
        cls_temperature: 2.0,
        done_temperature: 1.5,
        horizon_decay_lambda: fit_lam,
        conformal_score_quantile: Some(0.85),
        ood_surprise_threshold: Some(1.1),
    };
    let mut eng = td_eng(clone_w(&model), &permissive_nms(), 0.25).with_calibration(cal);
    eng.reset(&make_test_image(32, 32, 0), 55).unwrap();
    let forecast = eng.anticipate_calibrated(&disc_acts(&[0, 1, 2])).unwrap();
    assert!(
        forecast[0].uncertainty.as_ref().unwrap().reliability
            > forecast[2].uncertainty.as_ref().unwrap().reliability
    );

    let (reg_max, anchors) = (8usize, make_anchors(32, 32, &[8, 16, 32], 0.5));
    let a = anchors.len();
    let mut box_data = vec![0.0f32; 4 * reg_max * a];
    for side in 0..4 {
        for bin in 0..reg_max {
            box_data[(side * reg_max + bin) * a] = if bin == 3 { 40.0 } else { -40.0 };
        }
    }
    let head = HeadOutputV2 {
        box_raw: t_f32(&box_data, [1, 4 * reg_max, a]),
        cls_raw: Tensor::zeros([1, 3, a]),
        iou_raw: None,
        aux_box_raw: Vec::new(),
        mode: HeadMode::O2m,
        o2o: None,
        anchors,
        reg_max,
        num_classes: 3,
    };
    let (ents, stds) = dfl_box_uncertainty(&head, 0).unwrap();
    assert!(
        ents[0] < 1e-4 && (ents[1] - (reg_max as f32).ln()).abs() < 1e-4 && stds[0].iter().all(|&s| s < 1e-3)
    );

    let meta_cal = OmniWeightsMeta::new(model.config().clone(), OdeSolver::Euler, 2, Some(disc_space(4)))
        .unwrap()
        .with_calibration(cal)
        .unwrap();
    let (_, loaded_cal) =
        load_omni_weights_from_bytes(write_omni_weights_to_bytes(&model, &meta_cal, None).unwrap()).unwrap();
    assert_eq!(loaded_cal.calibration, Some(cal));
}

#[test]
fn gpu_planned_temporal_and_reflex_reliability_gating_parity() {
    let _lock = gpu_plan_lock();
    let Some(dev) = gpu() else { return };
    let model = clone_eval_on(&make_unc_model(7501, false), dev, DType::F32);
    let policy =
        FusionReliabilityPolicy::enabled_default().with_max_surprise_rel(1.0).with_min_obs_energy_ratio(0.25);
    let mut eng = td_eng(clone_eval_on(&model, dev, DType::F32), &permissive_nms(), 0.5)
        .with_emit_anticipated(false)
        .with_reliability_policy(policy);
    let mut eng_u = td_eng(clone_eval_on(&model, dev, DType::F32), &permissive_nms(), 0.5)
        .with_emit_anticipated(false)
        .with_predictive_fusion(false);
    let (clean0, clean1, blackout) =
        (make_test_image(32, 32, 0), make_test_image(32, 32, 1), black_image(32, 32));
    let _ = (eng.reset(&clean0, 11).unwrap(), eng_u.reset(&clean0, 11).unwrap());
    let big_prior = fp_to_device(&make_future_pyramid(1, 32, 32, 8.0, &mut Rng::seed(7502)), dev, DType::F32);

    eng.set_pending_prior(Some(big_prior.clone()));
    assert!(eng.detect_next(&blackout, None).unwrap().used_prior);
    for _ in 0..2 {
        eng.set_pending_prior(Some(big_prior.clone()));
        let mm = eng.detect_next(&clean1, None).unwrap();
        assert!(!mm.used_prior && mm.uncertainty.as_ref().unwrap().ood_flagged);
    }
    assert!(eng.plan_replays() >= 1, "refusal={:?}", eng.plan_refusal());

    let inf_t = |t: &Tensor| Tensor::full_with(t.dims(), f64::INFINITY, DType::F32, dev).unwrap();
    eng.set_pending_prior(Some(FuturePyramid {
        f3: inf_t(&big_prior.f3),
        f4: inf_t(&big_prior.f4),
        f5: inf_t(&big_prior.f5),
    }));
    let inf_o = eng.detect_next(&clean1, None).unwrap();
    assert!(!inf_o.used_prior && inf_o.detections.iter().all(|d| d.score.is_finite()));

    let mut runner = OmniReflexRunner::new(permissive_nms(), 0.5).unwrap().with_reliability_policy(
        FusionReliabilityPolicy::enabled_default().with_max_prior_age(2).with_max_surprise_rel(1e5),
    );
    runner.set_world_prior(Some(big_prior.clone()), None);
    let outs: Vec<_> = [&clean0, &clean1, &clean0, &clean1]
        .into_iter()
        .map(|f| runner.step(&model, None, f).unwrap())
        .collect();
    assert!(outs[2].used_plan && !outs[3].used_prior && runner.plan_replays() >= 1);

    if folo_core::backend::computes_f16(dev) {
        let mut e16 =
            td_eng(clone_eval_on(&make_unc_model(7509, false), dev, DType::F16), &permissive_nms(), 0.5)
                .with_emit_anticipated(false)
                .with_reliability_policy(policy);
        e16.reset(&clean0, 11).unwrap();
        e16.set_pending_prior(Some(fp_to_device(&big_prior, dev, DType::F16)));
        let o16 = e16.detect_next(&clean1, None).unwrap();
        assert!(!o16.used_prior && o16.detections.iter().all(|d| d.score.is_finite()));
    }
}
