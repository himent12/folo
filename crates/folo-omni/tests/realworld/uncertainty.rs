//! Integration tests for `folo_omni::uncertainty`:
//! - Default bit-identical parity (`PredictiveFusionGate` & `TemporalDetectEngine`),
//! - Blackout vs. prior-mismatch separation & hard/soft reliability gating (CPU + GPU planned),
//! - Stale-prior auto-abstention in `OmniReflexRunner`,
//! - Batched Rectified Flow ensemble dispersion & BALD mutual information,
//! - Temperature scaling, horizon reliability decay, split-conformal coverage, DFL box uncertainty,
//!   `.folo` calibration metadata round-trips, and `folo_api` wire serialization.

use crate::common;

use folo_api::{OmniForecastStep, OmniStepReport};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::decode::make_anchors;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, image_to_neg_one_tensor};

use folo_omni::{
    FoloOmniModel, FusionReliabilityPolicy, FuturePyramid, OMNI_FORMAT_SPEC, OmniCalibration,
    OmniModelConfig, OmniNeckFeatures, OmniReflexRunner, OmniScale, OmniWeightsMeta, PredictiveFusionGate,
    TemporalDetectEngine, binary_entropy_and_bald_mi, binary_nll_at_temperature, calibrate_detections,
    compute_surprise_and_gating, dfl_box_uncertainty, dfl_box_uncertainty_at, fit_conformal_threshold,
    fit_horizon_decay, fit_temperature_binary, load_omni_weights_from_bytes, sample_next_frame_omni_ensemble,
    write_omni_weights_to_bytes,
};

use common::{
    assert_bits_eq, disc_space, gpu, gpu_plan_lock, make_future_pyramid, make_test_image, max_abs_diff,
    perturb_zero_inits, sample_euler, tiny_cfg, to_cpu_f32,
};

fn black_image(w: u32, h: u32) -> Image {
    Image { width: w, height: h, data: vec![0u8; (w * h * 3) as usize] }
}

fn permissive_nms() -> NmsConfig {
    NmsConfig { conf: 0.01, iou: 0.5, max_det: 32, ..NmsConfig::default() }
}

fn make_perturbed_tiny_model(seed: u64, with_reward_done: bool) -> FoloOmniModel {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(with_reward_done)
    .with_memory_channels(4);
    let mut rng = Rng::seed(seed);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    model
}

fn assert_dets_exact(a: &[folo_vision::nms::Detection], b: &[folo_vision::nms::Detection], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: detection count mismatch ({} vs {})", a.len(), b.len());
    for (i, (da, db)) in a.iter().zip(b).enumerate() {
        assert_eq!(da.class, db.class, "{label}[{i}]: class mismatch");
        assert_eq!(da.score.to_bits(), db.score.to_bits(), "{label}[{i}]: score not bit-identical");
        assert_eq!(da.bbox.x1.to_bits(), db.bbox.x1.to_bits(), "{label}[{i}]: x1 mismatch");
        assert_eq!(da.bbox.y1.to_bits(), db.bbox.y1.to_bits(), "{label}[{i}]: y1 mismatch");
        assert_eq!(da.bbox.x2.to_bits(), db.bbox.x2.to_bits(), "{label}[{i}]: x2 mismatch");
        assert_eq!(da.bbox.y2.to_bits(), db.bbox.y2.to_bits(), "{label}[{i}]: y2 mismatch");
    }
}

#[test]
fn default_bit_identical_parity_gate_and_temporal_engine() {
    // 1. PredictiveFusionGate::forward vs forward_with_telemetry(None) and Some(1.0)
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

    let (ref_out, tele_none_out, tele_one_out, tele_zero_out, tele_tensor) = {
        let _ng = no_grad();
        let ref_out = gate.forward(&neck, &prior).unwrap();
        let (t_none, tele) = gate.forward_with_telemetry(&neck, &prior, None).unwrap();
        let (t_one, _) = gate.forward_with_telemetry(&neck, &prior, Some(1.0)).unwrap();
        let (t_zero, _) = gate.forward_with_telemetry(&neck, &prior, Some(0.0)).unwrap();
        (ref_out, t_none, t_one, t_zero, tele)
    };
    assert_eq!(tele_tensor.dims(), [1, 9]);
    let tv = to_cpu_f32(&tele_tensor);
    assert!(tv.iter().all(|v| v.is_finite() && *v >= 0.0));
    // Gate means must lie in (0, 1).
    for &gm in &tv[6..9] {
        assert!((0.0..=1.0).contains(&gm), "gate mean out of [0,1]: {gm}");
    }
    for (a, b, lbl) in [
        (&ref_out.n3, &tele_none_out.n3, "p3 none"),
        (&ref_out.n4, &tele_none_out.n4, "p4 none"),
        (&ref_out.n5, &tele_none_out.n5, "p5 none"),
        (&ref_out.n3, &tele_one_out.n3, "p3 one"),
        (&ref_out.n4, &tele_one_out.n4, "p4 one"),
        (&ref_out.n5, &tele_one_out.n5, "p5 one"),
        (&neck.n3, &tele_zero_out.n3, "p3 zero"),
        (&neck.n4, &tele_zero_out.n4, "p4 zero"),
        (&neck.n5, &tele_zero_out.n5, "p5 zero"),
    ] {
        assert_bits_eq(a, b, lbl);
    }

    // 2. TemporalDetectEngine default policy (disabled) produces bit-identical detections & None uncertainty.
    let model_a = make_perturbed_tiny_model(7002, true);
    let model_b = model_a.clone_weights().unwrap();
    model_b.eval();

    let nms = permissive_nms();
    let mut eng_a = TemporalDetectEngine::new(model_a, nms.clone(), 0.25).unwrap();
    let mut eng_b = TemporalDetectEngine::new(model_b, nms, 0.25)
        .unwrap()
        .with_reliability_policy(FusionReliabilityPolicy::default());
    assert!(!eng_a.reliability_policy().enabled);

    let img0 = make_test_image(32, 32, 0);
    let img1 = make_test_image(32, 32, 5);
    let r0a = eng_a.reset(&img0, 42).unwrap();
    let r0b = eng_b.reset(&img0, 42).unwrap();
    assert!(r0a.uncertainty.is_none() && r0b.uncertainty.is_none());
    assert_dets_exact(&r0a.detections, &r0b.detections, "reset dets");

    let r1a = eng_a.detect_next(&img1, Some(&Action::Discrete(1))).unwrap();
    let r1b = eng_b.detect_next(&img1, Some(&Action::Discrete(1))).unwrap();
    assert!(r1a.uncertainty.is_none() && r1b.uncertainty.is_none());
    assert_eq!(r1a.used_prior, r1b.used_prior);
    assert_dets_exact(&r1a.detections, &r1b.detections, "step1 dets");
    assert_dets_exact(&r1a.anticipated_detections, &r1b.anticipated_detections, "step1 ant");
    assert_eq!(r1a.reward.map(f32::to_bits), r1b.reward.map(f32::to_bits));
    assert_eq!(r1a.done_prob.map(f32::to_bits), r1b.done_prob.map(f32::to_bits));
}

#[test]
fn blackout_vs_prior_mismatch_separation_and_soft_attenuation() {
    // 1. Pure surprise/gating math: blackout vs mismatch vs soft attenuation.
    let policy_hard = FusionReliabilityPolicy::enabled_default()
        .with_max_surprise_rel(1.0)
        .with_min_obs_energy_ratio(0.25)
        .with_soft_attenuate(false);
    let ema = [1.0, 1.0, 1.0];

    // Blackout: tiny obs energy + huge relative surprise -> keep gate OPEN!
    let (u_blackout, s_blackout) = compute_surprise_and_gating(
        [0.8, 0.8, 0.8],
        [0.05, 0.05, 0.05],
        [0.5, 0.5, 0.5],
        Some(ema),
        Some(0.02),
        &policy_hard,
    );
    assert!(u_blackout.obs_energy_ratio < policy_hard.min_obs_energy_ratio);
    assert!(u_blackout.surprise_rel > policy_hard.max_surprise_rel);
    assert!(!u_blackout.abstained_prior && !u_blackout.ood_flagged);
    assert_eq!(s_blackout, 1.0);

    // Clean observation + wrong prior: healthy obs energy + high surprise -> ABSTAIN!
    let (u_ood, s_ood) = compute_surprise_and_gating(
        [2.5, 2.5, 2.5],
        [1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
        Some(ema),
        Some(1.0),
        &policy_hard,
    );
    assert!(u_ood.obs_energy_ratio >= policy_hard.min_obs_energy_ratio);
    assert!(u_ood.surprise_rel > policy_hard.max_surprise_rel);
    assert!(u_ood.abstained_prior && u_ood.ood_flagged);
    assert_eq!(s_ood, 0.0);

    // Soft attenuation: moderate surprise (0.5 * max < s < max) scales gamma strictly in (0, 1).
    let policy_soft = policy_hard.with_soft_attenuate(true);
    let (u_mid, s_mid) = compute_surprise_and_gating(
        [0.75, 0.75, 0.75],
        [1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
        Some(ema),
        Some(1.0),
        &policy_soft,
    );
    assert!(!u_mid.abstained_prior && !u_mid.ood_flagged);
    assert!(s_mid > 0.0 && s_mid < 1.0, "expected soft scale in (0, 1), got {s_mid}");

    // 2. End-to-end TinyTest TemporalDetectEngine blackout vs mismatched-prior separation!
    let model = make_perturbed_tiny_model(7101, false);
    // Boost gate gamma so predictive fusion vs raw neck produces distinct detections/logits.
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

    let policy = FusionReliabilityPolicy::enabled_default()
        .with_max_surprise_rel(1.0)
        .with_min_obs_energy_ratio(0.25)
        .with_soft_attenuate(false);
    let nms = permissive_nms();
    let mut eng = TemporalDetectEngine::new(model, nms.clone(), 0.25)
        .unwrap()
        .with_emit_anticipated(false)
        .with_reliability_policy(policy);
    let mut eng_raw = TemporalDetectEngine::new(model_raw, nms, 0.25)
        .unwrap()
        .with_emit_anticipated(false)
        .with_predictive_fusion(false);

    let clean_0 = make_test_image(32, 32, 1);
    let clean_1 = make_test_image(32, 32, 2);
    let blackout = black_image(32, 32);

    let r0 = eng.reset(&clean_0, 7).unwrap();
    assert!(r0.uncertainty.is_some());
    let _ = eng_raw.reset(&clean_0, 7).unwrap();

    // (a) Blacked-out observation with a strong non-zero prior: low obs_energy_ratio -> fusion STAYS OPEN!
    let mut prng = Rng::seed(7103);
    let big_prior = make_future_pyramid(1, 32, 32, 8.0, &mut prng);
    eng.set_pending_prior(Some(big_prior.clone()));
    let out_blackout = eng.detect_next(&blackout, None).unwrap();
    let unc_bo = out_blackout.uncertainty.as_ref().expect("blackout uncertainty");
    assert!(
        unc_bo.obs_energy_ratio < policy.min_obs_energy_ratio,
        "blackout obs_energy_ratio ({}) should be < {}",
        unc_bo.obs_energy_ratio,
        policy.min_obs_energy_ratio
    );
    assert!(!unc_bo.abstained_prior, "blackout must NOT abstain prior");
    assert!(!unc_bo.ood_flagged, "blackout must NOT flag OOD");
    assert!(out_blackout.used_prior, "fusion must remain active under blackout");

    // Advance raw engine on blackout so frame indices align before clean mismatch test.
    let _ = eng_raw.detect_next(&blackout, None).unwrap();

    // (b) Clean observation + strongly mismatched prior: healthy obs_energy_ratio + high surprise -> ABSTAINS!
    eng.set_pending_prior(Some(big_prior.clone()));
    let out_mismatch = eng.detect_next(&clean_1, None).unwrap();
    let out_raw = eng_raw.detect_next(&clean_1, None).unwrap();
    let unc_mm = out_mismatch.uncertainty.as_ref().expect("mismatch uncertainty");
    assert!(
        unc_mm.obs_energy_ratio >= policy.min_obs_energy_ratio,
        "clean frame obs_energy_ratio ({}) should be >= {}",
        unc_mm.obs_energy_ratio,
        policy.min_obs_energy_ratio
    );
    assert!(
        unc_mm.surprise_rel > policy.max_surprise_rel,
        "mismatched prior surprise_rel ({}) should exceed {}",
        unc_mm.surprise_rel,
        policy.max_surprise_rel
    );
    assert!(unc_mm.abstained_prior && unc_mm.ood_flagged, "mismatched prior must abstain & flag OOD");
    assert!(!out_mismatch.used_prior, "abstained step must report used_prior == false");
    // Output detections must match raw neck_raw (fusion disabled) bit-for-bit!
    assert_dets_exact(&out_mismatch.detections, &out_raw.detections, "abstained == raw neck");

    // Also verify directly at the neck tensor level that abstention equals raw neck_raw with 0.0 diff.
    let _ng = no_grad();
    let x_clean = image_to_neg_one_tensor(&clean_1, Device::Cpu, DType::F32).unwrap();
    let pyr = eng.model().encoder.forward(&x_clean).unwrap();
    let neck_raw = eng.model().neck.forward(&pyr).unwrap();
    let gate = eng.model().predictive_gate.as_ref().unwrap();
    let (fused_zero, _) = gate.forward_with_telemetry(&neck_raw, &big_prior, Some(0.0)).unwrap();
    assert_eq!(max_abs_diff(&to_cpu_f32(&fused_zero.n3), &to_cpu_f32(&neck_raw.n3)), 0.0);
    assert_eq!(max_abs_diff(&to_cpu_f32(&fused_zero.n4), &to_cpu_f32(&neck_raw.n4)), 0.0);
    assert_eq!(max_abs_diff(&to_cpu_f32(&fused_zero.n5), &to_cpu_f32(&neck_raw.n5)), 0.0);
}

#[test]
fn reflex_runner_stale_prior_abstention_and_refresh() {
    let model = make_perturbed_tiny_model(7201, false);
    let max_age = 2u64;
    // High max_surprise_rel so only prior staleness triggers abstention here.
    let policy =
        FusionReliabilityPolicy::enabled_default().with_max_prior_age(max_age).with_max_surprise_rel(1e5);
    let mut runner = OmniReflexRunner::new(permissive_nms(), 0.25).unwrap().with_reliability_policy(policy);

    let mut rng = Rng::seed(7202);
    let prior = make_future_pyramid(1, 32, 32, 0.25, &mut rng);
    runner.set_world_prior(Some(prior.clone()), None);
    assert_eq!(runner.prior_age_frames(), 0);

    // Run max_prior_age + 1 frames (ages 0, 1, 2): all <= max_prior_age -> fresh and fused.
    for step_idx in 0..=max_age {
        let out = runner.step(&model, None, &make_test_image(32, 32, step_idx as u8)).unwrap();
        let unc = out.uncertainty.as_ref().expect("reflex uncertainty");
        assert!(!unc.abstained_prior, "frame {step_idx} (age {step_idx} <= {max_age}) must not abstain");
        assert!(out.used_prior, "frame {step_idx} must use prior");
    }
    assert_eq!(runner.prior_age_frames(), max_age + 1);

    // Next frame (after max_prior_age + 1 frames without refresh): age == max_age + 1 > max_age -> ABSTAIN!
    let stale_out = runner.step(&model, None, &make_test_image(32, 32, 9)).unwrap();
    let stale_unc = stale_out.uncertainty.as_ref().expect("stale uncertainty");
    assert!(stale_unc.abstained_prior, "stale prior must auto-abstain");
    assert!(!stale_out.used_prior, "stale prior must not fuse");
    assert_eq!(stale_unc.reliability, 0.0);

    // Refreshing set_world_prior resets prior_age_frames to 0 and re-enables fusion.
    runner.set_world_prior(Some(prior), None);
    assert_eq!(runner.prior_age_frames(), 0);
    let fresh_out = runner.step(&model, None, &make_test_image(32, 32, 10)).unwrap();
    let fresh_unc = fresh_out.uncertainty.as_ref().expect("refreshed uncertainty");
    assert!(!fresh_unc.abstained_prior && fresh_out.used_prior);
}

#[test]
fn ensemble_dispersion_and_bald_mi() {
    let model = make_perturbed_tiny_model(7301, true);
    let mut rng = Rng::seed(7302);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let act = Tensor::from_slice(&[1u32, 2u32], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng);

    // 1. Deterministic init -> exact 0.0 dispersion and 0.0 BALD MI across K = 4 samples.
    let det_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true);
    let det_out = {
        let _ng = no_grad();
        sample_next_frame_omni_ensemble(&model, &ctx, &act, Some(&mem), None, &det_cfg, 4, 99, true).unwrap()
    };
    assert_eq!(det_out.num_samples, 4);
    assert_eq!(det_out.frames.dims(), [4, 3, 32, 32]);
    assert_eq!(det_out.mean_frame.dims(), [1, 3, 32, 32]);
    assert_eq!(det_out.flow_dispersion, 0.0);
    assert_eq!(det_out.future_feat_dispersion, Some(0.0));
    assert_eq!(det_out.reward_std, Some(0.0));
    assert_eq!(det_out.done_bald_mi, Some(0.0));
    assert!(det_out.done_entropy.unwrap() >= 0.0);

    // 2. Stochastic init (K = 4) -> strictly positive finite dispersion & BALD MI >= 0.0.
    let stoch_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false);
    let st_out = {
        let _ng = no_grad();
        sample_next_frame_omni_ensemble(&model, &ctx, &act, Some(&mem), None, &stoch_cfg, 4, 123, true)
            .unwrap()
    };
    assert!(st_out.flow_dispersion > 0.0 && st_out.flow_dispersion.is_finite());
    let f_disp = st_out.future_feat_dispersion.expect("future_feat_dispersion");
    assert!(f_disp > 0.0 && f_disp.is_finite(), "expected positive finite future disp, got {f_disp}");
    let r_std = st_out.reward_std.expect("reward_std");
    assert!(r_std >= 0.0 && r_std.is_finite());
    let d_ent = st_out.done_entropy.expect("done_entropy");
    let d_mi = st_out.done_bald_mi.expect("done_bald_mi");
    assert!(d_ent >= 0.0 && d_ent.is_finite());
    assert!(d_mi >= 0.0 && d_mi.is_finite());
    let unc = st_out.to_uncertainty();
    assert_eq!(unc.flow_dispersion, Some(st_out.flow_dispersion));
    assert_eq!(unc.done_bald_mi, Some(d_mi));

    // 3. Direct BALD MI mathematical checks: identical -> 0, maximally disagreeing -> > 0.5 nats.
    let (p_same, _, mi_same) = binary_entropy_and_bald_mi(&[0.3, 0.3, 0.3, 0.3]).unwrap();
    assert!((p_same - 0.3).abs() < 1e-6 && mi_same == 0.0);
    let (p_split, h_split, mi_split) = binary_entropy_and_bald_mi(&[0.01, 0.99, 0.01, 0.99]).unwrap();
    assert!((p_split - 0.5).abs() < 1e-6);
    assert!(h_split > 0.69 && mi_split > 0.60, "expected high BALD MI on split ensemble, got {mi_split}");
}

#[test]
fn calibration_temperature_conformal_horizon_dfl_and_folo_roundtrip() {
    // 1. Temperature scaling strictly lowers NLL on overconfident logits.
    let mut logits = Vec::with_capacity(200);
    let mut labels = Vec::with_capacity(200);
    for i in 0..200 {
        let pos = i % 2 == 0;
        let flip = i % 5 == 0; // 20% error rate despite extreme +/-5.0 logits (overconfident!)
        logits.push(if pos { 5.0f32 } else { -5.0f32 });
        labels.push(if flip { !pos } else { pos });
    }
    let nll_uncal = binary_nll_at_temperature(&logits, &labels, 1.0).unwrap();
    let t_fit = fit_temperature_binary(&logits, &labels).unwrap();
    let nll_cal = binary_nll_at_temperature(&logits, &labels, t_fit).unwrap();
    assert!(t_fit > 1.5, "overconfident logits should fit T > 1.5, got {t_fit}");
    assert!(nll_cal < nll_uncal - 0.3, "expected large NLL drop: {nll_cal} vs {nll_uncal}");

    // 2. Horizon decay recovery + TemporalDetectEngine::anticipate_calibrated.
    let horizons = [1usize, 2, 3, 4, 5, 6];
    let true_lam = 0.35f32;
    let accs: Vec<f32> = horizons.iter().map(|&h| 0.92 * (-true_lam * (h - 1) as f32).exp()).collect();
    let fit_lam = fit_horizon_decay(&horizons, &accs).unwrap();
    assert!((fit_lam - true_lam).abs() < 1e-3, "fit_lam={fit_lam} vs true={true_lam}");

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
    let forecast =
        eng.anticipate_calibrated(&[Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)]).unwrap();
    assert_eq!(eng.rollout_state().step, step_before, "anticipate_calibrated must restore live state");
    assert_eq!(forecast.len(), 3);
    for (idx, f) in forecast.iter().enumerate() {
        let u = f.uncertainty.as_ref().expect("calibrated forecast uncertainty");
        let want_rel = (-fit_lam * idx as f32).exp();
        assert!(
            (u.reliability - want_rel).abs() < 1e-5,
            "horizon {} rel {} != {}",
            idx + 1,
            u.reliability,
            want_rel
        );
        assert!(u.done_entropy.is_some());
    }
    assert!(
        forecast[0].uncertainty.as_ref().unwrap().reliability
            > forecast[1].uncertainty.as_ref().unwrap().reliability
            && forecast[1].uncertainty.as_ref().unwrap().reliability
                > forecast[2].uncertainty.as_ref().unwrap().reliability
    );

    // 3. Split-conformal finite-sample quantile & coverage >= 1 - alpha.
    let mut rng = Rng::seed(7402);
    let n_cal = 200usize;
    let n_test = 1000usize;
    let alpha = 0.10f32;
    let cal_scores: Vec<f32> = (0..n_cal).map(|_| rng.next_f32()).collect();
    let test_scores: Vec<f32> = (0..n_test).map(|_| rng.next_f32()).collect();
    let q_hat = fit_conformal_threshold(&cal_scores, alpha).unwrap();
    let covered = test_scores.iter().filter(|&&s| s <= q_hat).count();
    let emp_cov = covered as f32 / n_test as f32;
    assert!(
        emp_cov >= 1.0 - alpha - 0.03,
        "split-conformal empirical coverage {emp_cov:.3} below target {}",
        1.0 - alpha
    );
    // Exact order-statistic formula check on small array: n=9, alpha=0.1 -> ceil(10*0.9) = 9th = max.
    let small = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    assert_eq!(fit_conformal_threshold(&small, 0.1).unwrap(), 0.9);
    // Calibrate detections helper check.
    let c_dets = calibrate_detections(&forecast[0].detections, &cal, 1, None, None).unwrap();
    assert_eq!(c_dets.len(), forecast[0].detections.len());

    // 4. DFL 4-side box uncertainty: peaked -> ~0 entropy & ~0 std; uniform -> ln(reg_max) & analytic std.
    let reg_max = 8usize;
    let anchors = make_anchors(32, 32, &[8, 16, 32], 0.5);
    let a = anchors.len();
    let mut box_data = vec![0.0f32; 4 * reg_max * a];
    // Anchor 0: sharp spike at bin 3 on all 4 sides.
    for side in 0..4 {
        for bin in 0..reg_max {
            let c = side * reg_max + bin;
            box_data[c * a] = if bin == 3 { 40.0 } else { -40.0 };
        }
    }
    // Anchor 1: all 0.0 logits (exact uniform distribution over reg_max bins, stride = 8).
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
    assert!((ents[0] - e0).abs() < 1e-6 && s0 == stds[0]);
    assert!(e0 < 1e-4 && s0.iter().all(|&s| s < 1e-3), "peaked DFL should have ~0 uncertainty: {e0}, {s0:?}");
    let want_uni_ent = (reg_max as f32).ln();
    let want_uni_std = (((reg_max * reg_max - 1) as f32) / 12.0).sqrt() * 8.0;
    assert!((ents[1] - want_uni_ent).abs() < 1e-4, "uniform entropy {} != {want_uni_ent}", ents[1]);
    for &s in &stds[1] {
        assert!((s - want_uni_std).abs() < 1e-3, "uniform std {s} != {want_uni_std}");
    }

    // 5. OmniWeightsMeta .folo byte round-trip with & without calibration (preserving OMNI_FORMAT_SPEC = 1).
    let mcfg = tiny_cfg(32, 32, 3, 2);
    let base_model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7405)).unwrap();
    let meta_plain = OmniWeightsMeta::new(mcfg.clone(), OdeSolver::Euler, 2, Some(disc_space(5))).unwrap();
    assert_eq!(meta_plain.spec, OMNI_FORMAT_SPEC);
    assert!(meta_plain.calibration.is_none());
    let meta_json = serde_json::to_string(&meta_plain).unwrap();
    assert!(!meta_json.contains("calibration"), "None calibration must be skipped on serialization");
    let bytes_plain = write_omni_weights_to_bytes(&base_model, &meta_plain, None).unwrap();
    let (_, loaded_plain) = load_omni_weights_from_bytes(bytes_plain).unwrap();
    assert_eq!(loaded_plain, meta_plain);

    let meta_cal = meta_plain.clone().with_calibration(cal).unwrap();
    let bytes_cal = write_omni_weights_to_bytes(&base_model, &meta_cal, None).unwrap();
    let (_, loaded_cal) = load_omni_weights_from_bytes(bytes_cal).unwrap();
    assert_eq!(loaded_cal.spec, OMNI_FORMAT_SPEC);
    assert_eq!(loaded_cal.calibration, Some(cal));

    // 6. Wire type round-trip on OmniStepReport & OmniForecastStep.
    let summary = forecast[0].uncertainty.as_ref().unwrap().to_api_summary();
    let step_rep = OmniStepReport {
        step: 1,
        action_desc: "a0".into(),
        detections: vec![],
        anticipated_detections: vec![],
        reward: Some(0.5),
        done_prob: Some(0.1),
        done: Some(false),
        step_ms: 1.2,
        uncertainty: Some(summary),
    };
    let step_back: OmniStepReport = serde_json::from_str(&serde_json::to_string(&step_rep).unwrap()).unwrap();
    assert_eq!(step_back, step_rep);
    let fc_rep =
        OmniForecastStep { horizon: 1, detections: vec![], reward: None, done_prob: None, uncertainty: None };
    let fc_json = serde_json::to_string(&fc_rep).unwrap();
    assert!(!fc_json.contains("uncertainty"), "None uncertainty should be skipped on wire");
    let fc_back: OmniForecastStep = serde_json::from_str(&fc_json).unwrap();
    assert_eq!(fc_back, fc_rep);
}

#[test]
fn review_regressions_conformal_nan_gating_horizon_decay_ensemble_and_dfl() {
    use folo_omni::{
        OmniCalibration, OmniEnsembleOutput, SurpriseTracker, dfl_box_uncertainty_at,
        fit_conformal_threshold, fit_horizon_decay, fit_temperature_binary, sample_next_frame_omni_ensemble,
    };

    // 1. Split conformal: rank == n + 1 returns 1.0 for [0, 1]-bounded scores and Err for unbounded scores.
    assert_eq!(fit_conformal_threshold(&[0.2], 0.1).unwrap(), 1.0);
    assert!(fit_conformal_threshold(&[2.5], 0.1).is_err());

    // 2. All-zero logits return identity temperature 1.0; extreme equal logits with T=0.5 yield 0.5.
    assert_eq!(fit_temperature_binary(&[0.0, 0.0, 0.0], &[true, false, true]).unwrap(), 1.0);
    let cal_t = OmniCalibration { done_temperature: 0.5, ..OmniCalibration::default() };
    let p_max = cal_t.calibrate_done_logits(f32::MAX, f32::MAX).unwrap();
    assert!((p_max - 0.5).abs() < 1e-6, "equal f32::MAX logits must yield 0.5, got {p_max}");

    // 3. fit_horizon_decay anchors at min_h when min_h > 1 (e.g. [10, 11] with [0.8, 0.4] => ln(2)).
    let lam = fit_horizon_decay(&[10, 11], &[0.8, 0.4]).unwrap();
    assert!((lam - 2.0f32.ln()).abs() < 1e-2, "expected ln(2) ~= 0.693, got {lam}");

    // 4. SurpriseTracker NaN telemetry fails closed (abstained_prior = true, finite metrics).
    let mut tracker = SurpriseTracker::new();
    tracker.seed_from_obs_and_frame([1.0, 1.0, 1.0], Some(0.5));
    let policy = FusionReliabilityPolicy::enabled_default();
    let (unc_nan, scale_nan) = tracker
        .evaluate_and_update(&[f32::NAN, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5], &policy, Some(0.5))
        .unwrap();
    assert!(unc_nan.abstained_prior && unc_nan.ood_flagged && scale_nan == 0.0);
    assert!(unc_nan.reliability == 0.0 && unc_nan.surprise_rel.is_finite());

    // 5. NaN ensemble dispersion yields reliability == 0.0 (never 1.0).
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

    // 6. K = 3 deterministic identical ensemble yields exact 0.0 dispersion, and mismatched action
    //    leading dim is rejected instead of silently truncated.
    let model = make_perturbed_tiny_model(7601, false);
    let ctx_b2 = Tensor::zeros([2, 6, 32, 32]);
    let act_b2 = Tensor::from_vec(vec![0u32, 0, 1, 1], [2, 2]).unwrap();
    let det_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let ens_k3 =
        sample_next_frame_omni_ensemble(&model, &ctx_b2, &act_b2, None, None, &det_cfg, 3, 17, false)
            .unwrap();
    assert_eq!(ens_k3.flow_dispersion, 0.0, "identical K=3 members must report exact 0.0 dispersion");
    let bad_act = Tensor::from_vec(vec![0u32, 0, 1, 1, 2, 2], [3, 2]).unwrap();
    assert!(
        sample_next_frame_omni_ensemble(&model, &ctx_b2, &bad_act, None, None, &det_cfg, 2, 17, false)
            .is_err(),
        "mismatched action batch dim must be rejected"
    );

    // 7. dfl_box_uncertainty_at rejects malformed head with empty strides instead of panicking.
    let (mut head, _, _) = model.forward_vision(&Tensor::zeros([1, 3, 32, 32])).unwrap();
    head.anchors.strides.clear();
    assert!(dfl_box_uncertainty_at(&head, 0, 0).is_err());

    // 8. OmniReflexRunner with predictive fusion disabled must NOT report stale-prior abstention.
    let mut runner_off = OmniReflexRunner::new(permissive_nms(), 0.5)
        .unwrap()
        .with_reliability_policy(FusionReliabilityPolicy::enabled_default().with_max_prior_age(0));
    runner_off.set_use_predictive_fusion(false);
    let prior = make_future_pyramid(1, 32, 32, 0.5, &mut Rng::seed(7602));
    runner_off.set_world_prior(Some(prior), None);
    let img = make_test_image(32, 32, 1);
    let _ = runner_off.step(&model, None, &img).unwrap();
    let r_off = runner_off.step(&model, None, &img).unwrap();
    assert!(
        !r_off.uncertainty.as_ref().unwrap().abstained_prior,
        "fusion disabled must not falsely flag stale-prior abstention"
    );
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
    // Use iou_alpha = 0.5 (supported by GPU planned candidate decode when iou_head is enabled).
    let mut eng = TemporalDetectEngine::new(model.clone_weights().unwrap(), permissive_nms(), 0.5)
        .unwrap()
        .with_emit_anticipated(false)
        .with_reliability_policy(policy);
    eng.model().eval();

    let mut eng_unfused = TemporalDetectEngine::new(model.clone_weights().unwrap(), permissive_nms(), 0.5)
        .unwrap()
        .with_emit_anticipated(false)
        .with_predictive_fusion(false);
    eng_unfused.model().eval();

    let clean0 = make_test_image(32, 32, 0);
    let clean1 = make_test_image(32, 32, 1);
    let blackout = black_image(32, 32);
    let _ = eng.reset(&clean0, 11).unwrap();
    let _ = eng_unfused.reset(&clean0, 11).unwrap();

    let mut rng = Rng::seed(7502);
    let big_prior_cpu = make_future_pyramid(1, 32, 32, 8.0, &mut rng);
    let big_prior = FuturePyramid {
        f3: big_prior_cpu.f3.to_device(dev).unwrap(),
        f4: big_prior_cpu.f4.to_device(dev).unwrap(),
        f5: big_prior_cpu.f5.to_device(dev).unwrap(),
    };

    // Blackout stays open on GPU planned path.
    eng.set_pending_prior(Some(big_prior.clone()));
    let bo = eng.detect_next(&blackout, None).unwrap();
    let bo_u = bo.uncertainty.as_ref().expect("gpu blackout uncertainty");
    assert!(bo_u.obs_energy_ratio < policy.min_obs_energy_ratio && !bo_u.abstained_prior && bo.used_prior);

    // Clean observation + mismatched prior abstains on GPU planned path and replays plan by step 3.
    eng.set_pending_prior(Some(big_prior.clone()));
    let mm1 = eng.detect_next(&clean1, None).unwrap();
    let mm1_u = mm1.uncertainty.as_ref().expect("gpu mismatch uncertainty");
    assert!(
        mm1_u.obs_energy_ratio >= policy.min_obs_energy_ratio && mm1_u.abstained_prior && mm1_u.ood_flagged
    );
    assert!(!mm1.used_prior);

    // Third prior-bearing call triggers cached ForwardPlans replay and matches unfused detections!
    eng.set_pending_prior(Some(big_prior.clone()));
    let mm2 = eng.detect_next(&clean1, None).unwrap();
    let unfused_ref = eng_unfused.detect_next(&clean1, None).unwrap();
    assert!(!mm2.used_prior && mm2.uncertainty.as_ref().unwrap().abstained_prior);
    assert_eq!(mm2.detections.len(), unfused_ref.detections.len());
    assert!(
        eng.plan_replays() >= 1,
        "expected GPU plan replay on 3rd prior-bearing step, refusal={:?}",
        eng.plan_refusal()
    );

    // Non-finite (+Inf) prior on GPU planned path must abstain cleanly WITHOUT poisoning detections with NaN.
    let inf_prior = FuturePyramid {
        f3: Tensor::full_with(big_prior.f3.dims(), f64::INFINITY, DType::F32, dev).unwrap(),
        f4: Tensor::full_with(big_prior.f4.dims(), f64::INFINITY, DType::F32, dev).unwrap(),
        f5: Tensor::full_with(big_prior.f5.dims(), f64::INFINITY, DType::F32, dev).unwrap(),
    };
    eng.set_pending_prior(Some(inf_prior));
    let inf_out = eng.detect_next(&clean1, None).unwrap();
    assert!(inf_out.uncertainty.as_ref().unwrap().abstained_prior && !inf_out.used_prior);
    assert!(inf_out.detections.iter().all(|d| d.score.is_finite() && d.bbox.x1.is_finite()));

    // Reflex runner stale prior abstention + ForwardPlans replay (with >= 3 prior-bearing steps).
    let mut runner = OmniReflexRunner::new(permissive_nms(), 0.5).unwrap().with_reliability_policy(
        FusionReliabilityPolicy::enabled_default().with_max_prior_age(2).with_max_surprise_rel(1e5),
    );
    runner.set_world_prior(Some(big_prior.clone()), None);
    let r0 = runner.step(&model, None, &clean0).unwrap();
    let r1 = runner.step(&model, None, &clean1).unwrap();
    let r2 = runner.step(&model, None, &clean0).unwrap();
    let r3 = runner.step(&model, None, &clean1).unwrap();
    assert!(!r0.uncertainty.as_ref().unwrap().abstained_prior && r0.used_prior);
    assert!(!r1.uncertainty.as_ref().unwrap().abstained_prior && r1.used_prior);
    assert!(!r2.uncertainty.as_ref().unwrap().abstained_prior && r2.used_prior && r2.used_plan);
    assert!(r3.uncertainty.as_ref().unwrap().abstained_prior && !r3.used_prior);
    assert!(runner.plan_replays() >= 1);

    // F16 GPU planned abstention check on adapters supporting F16 compute.
    if folo_core::backend::computes_f16(dev) {
        let mut m16 = make_perturbed_tiny_model(7509, false);
        m16.to_dtype(DType::F16).unwrap();
        m16.to_device(dev).unwrap();
        m16.eval();
        let mut e16 = TemporalDetectEngine::new(m16, permissive_nms(), 0.5)
            .unwrap()
            .with_emit_anticipated(false)
            .with_reliability_policy(policy);
        let _ = e16.reset(&clean0, 11).unwrap();
        let big_f16 = FuturePyramid {
            f3: big_prior.f3.to_dtype(DType::F16).unwrap(),
            f4: big_prior.f4.to_dtype(DType::F16).unwrap(),
            f5: big_prior.f5.to_dtype(DType::F16).unwrap(),
        };
        e16.set_pending_prior(Some(big_f16));
        let o16 = e16.detect_next(&clean1, None).unwrap();
        assert!(o16.uncertainty.as_ref().unwrap().abstained_prior && !o16.used_prior);
        assert!(o16.detections.iter().all(|d| d.score.is_finite()));
    }
}
