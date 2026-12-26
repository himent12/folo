//! Integration tests for `folo_omni::uncertainty`:
//! default bit-identical parity, blackout vs. prior-mismatch gating (CPU + GPU planned),
//! stale-prior abstention in `OmniReflexRunner`, ensemble dispersion & BALD MI,
//! calibration / conformal / horizon decay / DFL box uncertainty, and `.folo` + wire round-trips.

use crate::common::*;
use folo_api::{OmniForecastStep, OmniStepReport};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::decode::make_anchors;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;
use folo_world::{OdeSolver, image_to_neg_one_tensor};

use folo_omni::{
    FoloOmniModel, FusionReliabilityPolicy, FuturePyramid, OMNI_FORMAT_SPEC, OmniCalibration,
    OmniEnsembleOutput, OmniNeckFeatures, OmniReflexRunner, OmniScale, OmniWeightsMeta, PredictiveFusionGate,
    SurpriseTracker, TemporalDetectEngine, binary_entropy_and_bald_mi, binary_nll_at_temperature,
    calibrate_detections, compute_surprise_and_gating, dfl_box_uncertainty, dfl_box_uncertainty_at,
    fit_conformal_threshold, fit_horizon_decay, fit_temperature_binary, load_omni_weights_from_bytes,
    sample_next_frame_omni_ensemble, write_omni_weights_to_bytes,
};

fn make_perturbed_tiny_model(seed: u64, with_reward_done: bool) -> FoloOmniModel {
    let model = new_perturbed_model(
        tiny_disc_cfg([32, 32], 3, 2, 4).with_reward_done(with_reward_done).with_memory_channels(4),
        seed,
    );
    model.eval();
    model
}

#[test]
fn default_bit_identical_parity_gate_and_temporal_engine() {
    let mut rng = Rng::seed(7001);
    let spec = OmniScale::TinyTest.spec();
    let gate = PredictiveFusionGate::new(spec.neck, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            g.copy_from(&Tensor::randn(g.dims(), 0.0, 0.35, &mut rng)).unwrap();
        }
    }
    let neck = OmniNeckFeatures {
        n2: None,
        n3: Tensor::randn([1, spec.neck[0], 4, 4], 0.0, 1.0, &mut rng),
        n4: Tensor::randn([1, spec.neck[1], 2, 2], 0.0, 1.0, &mut rng),
        n5: Tensor::randn([1, spec.neck[2], 1, 1], 0.0, 1.0, &mut rng),
    };
    let prior = make_future_pyramid(1, 32, 32, 1.0, &mut rng);

    let (ref_out, tele_none, tele_one, tele_zero, tele_t) = {
        let _ng = no_grad();
        let ref_out = gate.forward(&neck, &prior).unwrap();
        let (t_none, tele) = gate.forward_with_telemetry(&neck, &prior, None).unwrap();
        let (t_one, _) = gate.forward_with_telemetry(&neck, &prior, Some(1.0)).unwrap();
        let (t_zero, _) = gate.forward_with_telemetry(&neck, &prior, Some(0.0)).unwrap();
        (ref_out, t_none, t_one, t_zero, tele)
    };
    assert_eq!(tele_t.dims(), [1, 9]);
    let tv = to_cpu_f32(&tele_t);
    assert!(tv.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(tv[6..9].iter().all(|gm| (0.0..=1.0).contains(gm)));
    for (a, b, lbl) in [
        (&ref_out.n3, &tele_none.n3, "p3 none"),
        (&ref_out.n4, &tele_none.n4, "p4 none"),
        (&ref_out.n5, &tele_none.n5, "p5 none"),
        (&ref_out.n3, &tele_one.n3, "p3 one"),
        (&ref_out.n4, &tele_one.n4, "p4 one"),
        (&ref_out.n5, &tele_one.n5, "p5 one"),
        (&neck.n3, &tele_zero.n3, "p3 zero"),
        (&neck.n4, &tele_zero.n4, "p4 zero"),
        (&neck.n5, &tele_zero.n5, "p5 zero"),
    ] {
        assert_bits_eq(a, b, lbl);
    }

    let model_a = make_perturbed_tiny_model(7002, true);
    let model_b = model_a.clone_weights().unwrap();
    model_b.eval();
    let nms = permissive_nms();
    let mut eng_a = td_eng(model_a, &nms, 0.25);
    let mut eng_b = td_eng(model_b, &nms, 0.25).with_reliability_policy(FusionReliabilityPolicy::default());
    assert!(!eng_a.reliability_policy().enabled);

    let (img0, img1) = (make_test_image(32, 32, 0), make_test_image(32, 32, 5));
    let (r0a, r0b) = (eng_a.reset(&img0, 42).unwrap(), eng_b.reset(&img0, 42).unwrap());
    assert!(r0a.uncertainty.is_none() && r0b.uncertainty.is_none());
    assert_detections_bits_eq(&r0a.detections, &r0b.detections, "reset dets");

    let (r1a, r1b) = (
        eng_a.detect_next(&img1, Some(&Action::Discrete(1))).unwrap(),
        eng_b.detect_next(&img1, Some(&Action::Discrete(1))).unwrap(),
    );
    assert!(r1a.uncertainty.is_none() && r1b.uncertainty.is_none() && r1a.used_prior == r1b.used_prior);
    assert_detections_bits_eq(&r1a.detections, &r1b.detections, "step1 dets");
    assert_detections_bits_eq(&r1a.anticipated_detections, &r1b.anticipated_detections, "step1 ant");
    assert_eq!(r1a.reward.map(f32::to_bits), r1b.reward.map(f32::to_bits));
    assert_eq!(r1a.done_prob.map(f32::to_bits), r1b.done_prob.map(f32::to_bits));
}

#[test]
fn blackout_vs_prior_mismatch_separation_and_soft_attenuation() {
    let policy_hard = FusionReliabilityPolicy::enabled_default()
        .with_max_surprise_rel(1.0)
        .with_min_obs_energy_ratio(0.25)
        .with_soft_attenuate(false);
    let ema = [1.0; 3];

    let (u_bo, s_bo) =
        compute_surprise_and_gating([0.8; 3], [0.05; 3], [0.5; 3], Some(ema), Some(0.02), &policy_hard);
    assert!(
        u_bo.obs_energy_ratio < policy_hard.min_obs_energy_ratio
            && u_bo.surprise_rel > policy_hard.max_surprise_rel
    );
    assert!(!u_bo.abstained_prior && !u_bo.ood_flagged && s_bo == 1.0);

    let (u_ood, s_ood) =
        compute_surprise_and_gating([2.5; 3], [1.0; 3], [0.5; 3], Some(ema), Some(1.0), &policy_hard);
    assert!(
        u_ood.obs_energy_ratio >= policy_hard.min_obs_energy_ratio
            && u_ood.surprise_rel > policy_hard.max_surprise_rel
    );
    assert!(u_ood.abstained_prior && u_ood.ood_flagged && s_ood == 0.0);

    let policy_soft = policy_hard.with_soft_attenuate(true);
    let (u_mid, s_mid) =
        compute_surprise_and_gating([0.75; 3], [1.0; 3], [0.5; 3], Some(ema), Some(1.0), &policy_soft);
    assert!(!u_mid.abstained_prior && !u_mid.ood_flagged && s_mid > 0.0 && s_mid < 1.0);

    let model = make_perturbed_tiny_model(7101, false);
    {
        let _ng = no_grad();
        let gate = model.predictive_gate.as_ref().unwrap();
        let mut r = Rng::seed(7102);
        for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            g.copy_from(&Tensor::randn(g.dims(), 0.0, 1.5, &mut r)).unwrap();
        }
    }
    let model_raw = model.clone_weights().unwrap();
    model_raw.eval();

    let nms = permissive_nms();
    let mut eng = td_eng(model, &nms, 0.25).with_emit_anticipated(false).with_reliability_policy(policy_hard);
    let mut eng_raw =
        td_eng(model_raw, &nms, 0.25).with_emit_anticipated(false).with_predictive_fusion(false);

    let (clean_0, clean_1, blackout) =
        (make_test_image(32, 32, 1), make_test_image(32, 32, 2), black_image(32, 32));
    assert!(eng.reset(&clean_0, 7).unwrap().uncertainty.is_some());
    let _ = eng_raw.reset(&clean_0, 7).unwrap();

    let big_prior = make_future_pyramid(1, 32, 32, 8.0, &mut Rng::seed(7103));
    eng.set_pending_prior(Some(big_prior.clone()));
    let out_bo = eng.detect_next(&blackout, None).unwrap();
    let unc_bo = out_bo.uncertainty.as_ref().expect("blackout uncertainty");
    assert!(
        unc_bo.obs_energy_ratio < policy_hard.min_obs_energy_ratio
            && !unc_bo.abstained_prior
            && !unc_bo.ood_flagged
            && out_bo.used_prior
    );
    let _ = eng_raw.detect_next(&blackout, None).unwrap();

    eng.set_pending_prior(Some(big_prior.clone()));
    let out_mm = eng.detect_next(&clean_1, None).unwrap();
    let out_raw = eng_raw.detect_next(&clean_1, None).unwrap();
    let unc_mm = out_mm.uncertainty.as_ref().expect("mismatch uncertainty");
    assert!(
        unc_mm.obs_energy_ratio >= policy_hard.min_obs_energy_ratio
            && unc_mm.surprise_rel > policy_hard.max_surprise_rel
            && unc_mm.abstained_prior
            && unc_mm.ood_flagged
            && !out_mm.used_prior
    );
    assert_detections_bits_eq(&out_mm.detections, &out_raw.detections, "abstained == raw neck");

    let _ng = no_grad();
    let x_clean = image_to_neg_one_tensor(&clean_1, Device::Cpu, DType::F32).unwrap();
    let neck_raw = eng.model().neck.forward(&eng.model().encoder.forward(&x_clean).unwrap()).unwrap();
    let (fused_zero, _) = eng
        .model()
        .predictive_gate
        .as_ref()
        .unwrap()
        .forward_with_telemetry(&neck_raw, &big_prior, Some(0.0))
        .unwrap();
    for (a, b) in
        [(&fused_zero.n3, &neck_raw.n3), (&fused_zero.n4, &neck_raw.n4), (&fused_zero.n5, &neck_raw.n5)]
    {
        assert_eq!(tensor_max_abs(a, b), 0.0);
    }
}

#[test]
fn reflex_runner_stale_prior_abstention_and_refresh() {
    let model = make_perturbed_tiny_model(7201, false);
    let max_age = 2u64;
    let policy =
        FusionReliabilityPolicy::enabled_default().with_max_prior_age(max_age).with_max_surprise_rel(1e5);
    let mut runner = OmniReflexRunner::new(permissive_nms(), 0.25).unwrap().with_reliability_policy(policy);
    let prior = make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(7202));
    runner.set_world_prior(Some(prior.clone()), None);
    assert_eq!(runner.prior_age_frames(), 0);

    for step_idx in 0..=max_age {
        let out = runner.step(&model, None, &make_test_image(32, 32, step_idx as u8)).unwrap();
        assert!(!out.uncertainty.as_ref().unwrap().abstained_prior && out.used_prior);
    }
    assert_eq!(runner.prior_age_frames(), max_age + 1);

    let stale = runner.step(&model, None, &make_test_image(32, 32, 9)).unwrap();
    let stale_u = stale.uncertainty.as_ref().unwrap();
    assert!(stale_u.abstained_prior && !stale.used_prior && stale_u.reliability == 0.0);

    runner.set_world_prior(Some(prior), None);
    assert_eq!(runner.prior_age_frames(), 0);
    let fresh = runner.step(&model, None, &make_test_image(32, 32, 10)).unwrap();
    assert!(!fresh.uncertainty.as_ref().unwrap().abstained_prior && fresh.used_prior);
}

#[test]
fn ensemble_dispersion_and_bald_mi() {
    let model = make_perturbed_tiny_model(7301, true);
    let mut rng = Rng::seed(7302);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let act = Tensor::from_slice(&[1u32, 2u32], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng);

    let det_out = {
        let _ng = no_grad();
        sample_next_frame_omni_ensemble(
            &model,
            &ctx,
            &act,
            Some(&mem),
            None,
            &sample_euler(2, true),
            4,
            99,
            true,
        )
        .unwrap()
    };
    assert_eq!(
        (det_out.num_samples, det_out.frames.dims(), det_out.mean_frame.dims()),
        (4, &[4, 3, 32, 32][..], &[1, 3, 32, 32][..])
    );
    assert_eq!(
        (det_out.flow_dispersion, det_out.future_feat_dispersion, det_out.reward_std, det_out.done_bald_mi),
        (0.0, Some(0.0), Some(0.0), Some(0.0))
    );
    assert!(det_out.done_entropy.unwrap() >= 0.0);

    let st_out = {
        let _ng = no_grad();
        sample_next_frame_omni_ensemble(
            &model,
            &ctx,
            &act,
            Some(&mem),
            None,
            &sample_euler(2, false),
            4,
            123,
            true,
        )
        .unwrap()
    };
    let (f_disp, r_std, d_ent, d_mi) = (
        st_out.future_feat_dispersion.unwrap(),
        st_out.reward_std.unwrap(),
        st_out.done_entropy.unwrap(),
        st_out.done_bald_mi.unwrap(),
    );
    assert!(
        st_out.flow_dispersion > 0.0
            && st_out.flow_dispersion.is_finite()
            && f_disp > 0.0
            && f_disp.is_finite()
            && r_std >= 0.0
            && r_std.is_finite()
            && d_ent >= 0.0
            && d_ent.is_finite()
            && d_mi >= 0.0
            && d_mi.is_finite()
    );
    let unc = st_out.to_uncertainty();
    assert_eq!((unc.flow_dispersion, unc.done_bald_mi), (Some(st_out.flow_dispersion), Some(d_mi)));

    let (p_same, _, mi_same) = binary_entropy_and_bald_mi(&[0.3; 4]).unwrap();
    assert!((p_same - 0.3).abs() < 1e-6 && mi_same == 0.0);
    let (p_split, h_split, mi_split) = binary_entropy_and_bald_mi(&[0.01, 0.99, 0.01, 0.99]).unwrap();
    assert!((p_split - 0.5).abs() < 1e-6 && h_split > 0.69 && mi_split > 0.60);
}

#[test]
fn calibration_temperature_conformal_horizon_dfl_and_folo_roundtrip() {
    let logits: Vec<f32> = (0..200).map(|i| if i % 2 == 0 { 5.0 } else { -5.0 }).collect();
    let labels: Vec<bool> = (0..200).map(|i| (i % 2 == 0) ^ (i % 5 == 0)).collect();
    let nll_uncal = binary_nll_at_temperature(&logits, &labels, 1.0).unwrap();
    let t_fit = fit_temperature_binary(&logits, &labels).unwrap();
    let nll_cal = binary_nll_at_temperature(&logits, &labels, t_fit).unwrap();
    assert!(t_fit > 1.5 && nll_cal < nll_uncal - 0.3);

    let horizons = [1usize, 2, 3, 4, 5, 6];
    let true_lam = 0.35f32;
    let accs: Vec<f32> = horizons.iter().map(|&h| 0.92 * (-true_lam * (h - 1) as f32).exp()).collect();
    let fit_lam = fit_horizon_decay(&horizons, &accs).unwrap();
    assert!((fit_lam - true_lam).abs() < 1e-3);

    let model = make_perturbed_tiny_model(7401, true);
    let cal = OmniCalibration {
        cls_temperature: 2.0,
        done_temperature: 1.5,
        horizon_decay_lambda: fit_lam,
        conformal_score_quantile: Some(0.85),
        ood_surprise_threshold: Some(1.1),
    };
    let mut eng = TemporalDetectEngine::with_sample_config(
        model.clone_weights().unwrap(),
        sample_euler(1, true),
        permissive_nms(),
        0.25,
    )
    .unwrap()
    .with_calibration(cal);
    let _ = eng.reset(&make_test_image(32, 32, 0), 55).unwrap();
    let step_before = eng.rollout_state().step;
    let forecast = eng.anticipate_calibrated(&disc_acts(&[0, 1, 2])).unwrap();
    assert_eq!((eng.rollout_state().step, forecast.len()), (step_before, 3));
    for (idx, f) in forecast.iter().enumerate() {
        let u = f.uncertainty.as_ref().unwrap();
        assert!((u.reliability - (-fit_lam * idx as f32).exp()).abs() < 1e-5 && u.done_entropy.is_some());
    }
    assert!(
        forecast[0].uncertainty.as_ref().unwrap().reliability
            > forecast[1].uncertainty.as_ref().unwrap().reliability
            && forecast[1].uncertainty.as_ref().unwrap().reliability
                > forecast[2].uncertainty.as_ref().unwrap().reliability
    );

    let mut rng = Rng::seed(7402);
    let alpha = 0.10f32;
    let cal_scores: Vec<f32> = (0..200).map(|_| rng.next_f32()).collect();
    let test_scores: Vec<f32> = (0..1000).map(|_| rng.next_f32()).collect();
    let q_hat = fit_conformal_threshold(&cal_scores, alpha).unwrap();
    let emp_cov = test_scores.iter().filter(|&&s| s <= q_hat).count() as f32 / 1000.0;
    assert!(emp_cov >= 1.0 - alpha - 0.03);
    assert_eq!(fit_conformal_threshold(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 0.1).unwrap(), 0.9);
    assert_eq!(
        calibrate_detections(&forecast[0].detections, &cal, 1, None, None).unwrap().len(),
        forecast[0].detections.len()
    );

    // DFL 4-side box uncertainty.
    let reg_max = 8usize;
    let anchors = make_anchors(32, 32, &[8, 16, 32], 0.5);
    let a = anchors.len();
    let mut box_data = vec![0.0f32; 4 * reg_max * a];
    for side in 0..4 {
        for bin in 0..reg_max {
            box_data[(side * reg_max + bin) * a] = if bin == 3 { 40.0 } else { -40.0 };
        }
    }
    let head = HeadOutputV2 {
        box_raw: Tensor::from_slice(&box_data, [1, 4 * reg_max, a]).unwrap(),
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
    let (e0, s0) = dfl_box_uncertainty_at(&head, 0, 0).unwrap();
    assert!((ents[0] - e0).abs() < 1e-6 && s0 == stds[0] && e0 < 1e-4 && s0.iter().all(|&s| s < 1e-3));
    let want_uni_std = (((reg_max * reg_max - 1) as f32) / 12.0).sqrt() * 8.0;
    assert!((ents[1] - (reg_max as f32).ln()).abs() < 1e-4);
    assert!(stds[1].iter().all(|&s| (s - want_uni_std).abs() < 1e-3));

    // OmniWeightsMeta .folo byte round-trip with & without calibration.
    let mcfg = tiny_cfg(32, 32, 3, 2);
    let base_model = new_model(mcfg.clone(), 7405);
    let meta_plain = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 2, Some(disc_space(5))).unwrap();
    assert_eq!(meta_plain.spec, OMNI_FORMAT_SPEC);
    assert!(meta_plain.calibration.is_none());
    assert_json_omits_and_roundtrips(&meta_plain, &["calibration"]);
    let (_, loaded_plain) = roundtrip_omni_bytes(&base_model, OdeSolver::Euler, 2, Some(disc_space(5)));
    assert_eq!(loaded_plain, meta_plain);

    let meta_cal = meta_plain.with_calibration(cal).unwrap();
    let (_, loaded_cal) =
        load_omni_weights_from_bytes(write_omni_weights_to_bytes(&base_model, &meta_cal, None).unwrap())
            .unwrap();
    assert_eq!((loaded_cal.spec, loaded_cal.calibration), (OMNI_FORMAT_SPEC, Some(cal)));

    // Wire type round-trip on OmniStepReport & OmniForecastStep.
    let step_rep = OmniStepReport {
        step: 1,
        action_desc: "a0".into(),
        detections: vec![],
        anticipated_detections: vec![],
        reward: Some(0.5),
        done_prob: Some(0.1),
        done: Some(false),
        step_ms: 1.2,
        uncertainty: Some(forecast[0].uncertainty.as_ref().unwrap().to_api_summary()),
    };
    assert_json_omits_and_roundtrips(&step_rep, &[]);
    let fc_rep =
        OmniForecastStep { horizon: 1, detections: vec![], reward: None, done_prob: None, uncertainty: None };
    assert_json_omits_and_roundtrips(&fc_rep, &["uncertainty"]);
}

#[test]
fn review_regressions_conformal_nan_gating_horizon_decay_ensemble_and_dfl() {
    assert_eq!(fit_conformal_threshold(&[0.2], 0.1).unwrap(), 1.0);
    assert!(fit_conformal_threshold(&[2.5], 0.1).is_err());

    assert_eq!(fit_temperature_binary(&[0.0; 3], &[true, false, true]).unwrap(), 1.0);
    let cal_t = OmniCalibration { done_temperature: 0.5, ..OmniCalibration::default() };
    assert!((cal_t.calibrate_done_logits(f32::MAX, f32::MAX).unwrap() - 0.5).abs() < 1e-6);

    assert!((fit_horizon_decay(&[10, 11], &[0.8, 0.4]).unwrap() - 2.0f32.ln()).abs() < 1e-2);

    let mut tracker = SurpriseTracker::new();
    tracker.seed_from_obs_and_frame([1.0; 3], Some(0.5));
    let (unc_nan, scale_nan) = tracker
        .evaluate_and_update(
            &[f32::NAN, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5],
            &FusionReliabilityPolicy::enabled_default(),
            Some(0.5),
        )
        .unwrap();
    assert!(
        unc_nan.abstained_prior
            && unc_nan.ood_flagged
            && scale_nan == 0.0
            && unc_nan.reliability == 0.0
            && unc_nan.surprise_rel.is_finite()
    );

    let nan_ens = OmniEnsembleOutput {
        frames: Tensor::zeros([1, 3, 4, 4]),
        mean_frame: Tensor::zeros([1, 3, 4, 4]),
        future_pyramids: None,
        mean_future_pyramid: None,
        memory: None,
        num_samples: 1,
        flow_dispersion: f32::NAN,
        future_feat_dispersion: None,
        reward_mean: None,
        reward_std: None,
        done_prob_mean: None,
        done_entropy: None,
        done_bald_mi: None,
    };
    assert_eq!(nan_ens.to_uncertainty().reliability, 0.0);

    let model = make_perturbed_tiny_model(7601, false);
    let ctx_b2 = Tensor::zeros([2, 6, 32, 32]);
    let act_b2 = Tensor::from_vec(vec![0u32, 0, 1, 1], [2, 2]).unwrap();
    let det_cfg = sample_euler(1, true);
    let ens_k3 =
        sample_next_frame_omni_ensemble(&model, &ctx_b2, &act_b2, None, None, &det_cfg, 3, 17, false)
            .unwrap();
    assert_eq!(ens_k3.flow_dispersion, 0.0);
    let bad_act = Tensor::from_vec(vec![0u32, 0, 1, 1, 2, 2], [3, 2]).unwrap();
    assert!(
        sample_next_frame_omni_ensemble(&model, &ctx_b2, &bad_act, None, None, &det_cfg, 2, 17, false)
            .is_err()
    );

    let (mut head, _, _) = model.forward_vision(&Tensor::zeros([1, 3, 32, 32])).unwrap();
    head.anchors.strides.clear();
    assert!(dfl_box_uncertainty_at(&head, 0, 0).is_err());

    let mut runner_off = OmniReflexRunner::new(permissive_nms(), 0.5)
        .unwrap()
        .with_reliability_policy(FusionReliabilityPolicy::enabled_default().with_max_prior_age(0));
    runner_off.set_use_predictive_fusion(false);
    runner_off.set_world_prior(Some(make_future_pyramid(1, 32, 32, 0.5, &mut Rng::seed(7602))), None);
    let img = make_test_image(32, 32, 1);
    let _ = runner_off.step(&model, None, &img).unwrap();
    assert!(!runner_off.step(&model, None, &img).unwrap().uncertainty.as_ref().unwrap().abstained_prior);
}

#[test]
fn gpu_planned_temporal_and_reflex_reliability_gating_parity() {
    let _lock = gpu_plan_lock();
    let Some(dev) = gpu() else { return };

    let mut model = make_perturbed_tiny_model(7501, false);
    model.to_device(dev).unwrap();
    model.eval();

    let policy =
        FusionReliabilityPolicy::enabled_default().with_max_surprise_rel(1.0).with_min_obs_energy_ratio(0.25);
    let mut eng = td_eng(model.clone_weights().unwrap(), &permissive_nms(), 0.5)
        .with_emit_anticipated(false)
        .with_reliability_policy(policy);
    eng.model().eval();
    let mut eng_unfused = td_eng(model.clone_weights().unwrap(), &permissive_nms(), 0.5)
        .with_emit_anticipated(false)
        .with_predictive_fusion(false);
    eng_unfused.model().eval();

    let (clean0, clean1, blackout) =
        (make_test_image(32, 32, 0), make_test_image(32, 32, 1), black_image(32, 32));
    let _ = eng.reset(&clean0, 11).unwrap();
    let _ = eng_unfused.reset(&clean0, 11).unwrap();

    let big_prior = fp_to_device(&make_future_pyramid(1, 32, 32, 8.0, &mut Rng::seed(7502)), dev, DType::F32);

    eng.set_pending_prior(Some(big_prior.clone()));
    let bo = eng.detect_next(&blackout, None).unwrap();
    let bo_u = bo.uncertainty.as_ref().unwrap();
    assert!(bo_u.obs_energy_ratio < policy.min_obs_energy_ratio && !bo_u.abstained_prior && bo.used_prior);

    eng.set_pending_prior(Some(big_prior.clone()));
    let mm1 = eng.detect_next(&clean1, None).unwrap();
    let mm1_u = mm1.uncertainty.as_ref().unwrap();
    assert!(
        mm1_u.obs_energy_ratio >= policy.min_obs_energy_ratio
            && mm1_u.abstained_prior
            && mm1_u.ood_flagged
            && !mm1.used_prior
    );

    eng.set_pending_prior(Some(big_prior.clone()));
    let mm2 = eng.detect_next(&clean1, None).unwrap();
    let unfused_ref = eng_unfused.detect_next(&clean1, None).unwrap();
    assert!(!mm2.used_prior && mm2.uncertainty.as_ref().unwrap().abstained_prior);
    assert_eq!(mm2.detections.len(), unfused_ref.detections.len());
    assert!(eng.plan_replays() >= 1, "refusal={:?}", eng.plan_refusal());

    let inf_prior = FuturePyramid {
        f3: Tensor::full_with(big_prior.f3.dims(), f64::INFINITY, DType::F32, dev).unwrap(),
        f4: Tensor::full_with(big_prior.f4.dims(), f64::INFINITY, DType::F32, dev).unwrap(),
        f5: Tensor::full_with(big_prior.f5.dims(), f64::INFINITY, DType::F32, dev).unwrap(),
    };
    eng.set_pending_prior(Some(inf_prior));
    let inf_out = eng.detect_next(&clean1, None).unwrap();
    assert!(inf_out.uncertainty.as_ref().unwrap().abstained_prior && !inf_out.used_prior);
    assert!(inf_out.detections.iter().all(|d| d.score.is_finite() && d.bbox.x1.is_finite()));

    let mut runner = OmniReflexRunner::new(permissive_nms(), 0.5).unwrap().with_reliability_policy(
        FusionReliabilityPolicy::enabled_default().with_max_prior_age(2).with_max_surprise_rel(1e5),
    );
    runner.set_world_prior(Some(big_prior.clone()), None);
    let outs: Vec<_> = [&clean0, &clean1, &clean0, &clean1]
        .into_iter()
        .map(|f| runner.step(&model, None, f).unwrap())
        .collect();
    assert!(!outs[0].uncertainty.as_ref().unwrap().abstained_prior && outs[0].used_prior);
    assert!(!outs[1].uncertainty.as_ref().unwrap().abstained_prior && outs[1].used_prior);
    assert!(
        !outs[2].uncertainty.as_ref().unwrap().abstained_prior && outs[2].used_prior && outs[2].used_plan
    );
    assert!(outs[3].uncertainty.as_ref().unwrap().abstained_prior && !outs[3].used_prior);
    assert!(runner.plan_replays() >= 1);

    if folo_core::backend::computes_f16(dev) {
        let mut m16 = make_perturbed_tiny_model(7509, false);
        m16.to_dtype(DType::F16).unwrap();
        m16.to_device(dev).unwrap();
        m16.eval();
        let mut e16 =
            td_eng(m16, &permissive_nms(), 0.5).with_emit_anticipated(false).with_reliability_policy(policy);
        let _ = e16.reset(&clean0, 11).unwrap();
        e16.set_pending_prior(Some(fp_to_device(&big_prior, dev, DType::F16)));
        let o16 = e16.detect_next(&clean1, None).unwrap();
        assert!(o16.uncertainty.as_ref().unwrap().abstained_prior && !o16.used_prior);
        assert!(o16.detections.iter().all(|d| d.score.is_finite()));
    }
}
