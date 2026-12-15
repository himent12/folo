//! Integration tests for unsupervised test-time venue adaptation (`VenueColorProfile`,
//! `VenueColorCalibrator`, `VenueAdaptConfig`, `NormAffineSnapshot`, `VenueAdaptReport`,
//! and `adapt_group_norm_affine`).

use crate::common;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, is_grad_enabled, no_grad, with_no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, NormAffineSnapshot, OmniModelConfig, OmniScale, VenueAdaptConfig, VenueAdaptReport,
    VenueColorCalibrator, VenueColorProfile, adapt_group_norm_affine,
};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::WorldActionConfig;

use common::{gpu, make_test_image, make_tiny_latent_model, make_tiny_model, to_cpu_f32};

fn snapshot_all_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_parameters()
        .into_iter()
        .map(|(n, p)| (n, to_cpu_f32(&p).into_iter().map(f32::to_bits).collect()))
        .collect()
}

fn is_target_gn_param(name: &str, adapt_dynamics: bool) -> bool {
    let in_scope = name.starts_with("encoder.")
        || name.starts_with("neck.")
        || (adapt_dynamics
            && name.starts_with("dynamics.")
            && !name.starts_with("dynamics.up.")
            && !name.starts_with("dynamics.out_norm."));
    if !in_scope || !(name.ends_with(".weight") || name.ends_with(".bias")) {
        return false;
    }
    let parent = name.rsplit_once('.').map_or("", |(p, _)| p);
    let leaf = parent.rsplit('.').next().unwrap_or("");
    matches!(leaf, "norm" | "norm1" | "norm2" | "out_norm")
}

fn assert_detections_bits_eq(a: &[Detection], b: &[Detection], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: detection count mismatch ({} vs {})", a.len(), b.len());
    for (i, (da, db)) in a.iter().zip(b).enumerate() {
        assert_eq!(da.class, db.class, "{label}[{i}]: class mismatch");
        assert_eq!(da.score.to_bits(), db.score.to_bits(), "{label}[{i}]: score mismatch");
        assert_eq!(da.bbox.x1.to_bits(), db.bbox.x1.to_bits(), "{label}[{i}]: x1 mismatch");
        assert_eq!(da.bbox.y1.to_bits(), db.bbox.y1.to_bits(), "{label}[{i}]: y1 mismatch");
        assert_eq!(da.bbox.x2.to_bits(), db.bbox.x2.to_bits(), "{label}[{i}]: x2 mismatch");
        assert_eq!(da.bbox.y2.to_bits(), db.bbox.y2.to_bits(), "{label}[{i}]: y2 mismatch");
    }
}

fn make_shifted_warm_dark_image(src: &Image) -> Image {
    let mut data = Vec::with_capacity(src.data.len());
    for rgb in src.data.as_chunks::<3>().0 {
        let r = ((f32::from(rgb[0]) * 0.55 + 24.0).clamp(0.0, 255.0)) as u8;
        let g = ((f32::from(rgb[1]) * 0.45 + 10.0).clamp(0.0, 255.0)) as u8;
        let b = ((f32::from(rgb[2]) * 0.35 + 4.0).clamp(0.0, 255.0)) as u8;
        data.extend_from_slice(&[r, g, b]);
    }
    Image { width: src.width, height: src.height, data }
}

#[test]
fn photometric_profile_and_calibrator_identity_shift_flat_and_errors() {
    let neutral = VenueColorProfile::neutral();
    assert_eq!(neutral.mean, [0.5; 3]);
    assert_eq!(neutral.std, [0.25; 3]);
    let json = serde_json::to_string(&neutral).unwrap();
    let parsed: VenueColorProfile = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, neutral);

    let source_frames: Vec<Image> = (0..6u8).map(|i| make_test_image(32, 32, i)).collect();
    let source_prof = VenueColorProfile::from_frames(&source_frames).unwrap();
    for c in 0..3 {
        assert!(source_prof.mean[c] > 0.2 && source_prof.mean[c] < 0.8);
        assert!(source_prof.std[c] > 0.15 && source_prof.std[c] < 0.45);
    }

    // Exact identity when source == target.
    let id_cal = VenueColorCalibrator::fit(source_prof, &source_frames, 1.0, 2.5).unwrap();
    assert_eq!(id_cal.gain(), [1.0, 1.0, 1.0]);
    assert_eq!(id_cal.bias(), [0.0, 0.0, 0.0]);
    assert_eq!(id_cal.apply_all(&source_frames).unwrap(), source_frames);
    assert!(id_cal.apply_all(&[]).unwrap().is_empty());

    // Warm/dark shifted venue clip mapped tightly back toward source profile.
    let shifted_frames: Vec<Image> = source_frames.iter().map(make_shifted_warm_dark_image).collect();
    let shifted_prof = VenueColorProfile::from_frames(&shifted_frames).unwrap();
    let pre_mean_err: f32 =
        (0..3).map(|c| (shifted_prof.mean[c] - source_prof.mean[c]).abs()).sum::<f32>() / 3.0;
    let pre_std_err: f32 =
        (0..3).map(|c| (shifted_prof.std[c] - source_prof.std[c]).abs()).sum::<f32>() / 3.0;
    assert!(pre_mean_err > 0.15, "expected large photometric mean shift, got {pre_mean_err}");
    assert!(pre_std_err > 0.10, "expected large photometric std shift, got {pre_std_err}");

    let cal = VenueColorCalibrator::fit(source_prof, &shifted_frames, 1.0, 4.0).unwrap();
    let calibrated = cal.apply_all(&shifted_frames).unwrap();
    // Determinism check.
    assert_eq!(cal.apply_all(&shifted_frames).unwrap(), calibrated);
    let post_prof = VenueColorProfile::from_frames(&calibrated).unwrap();
    for c in 0..3 {
        assert!(
            (post_prof.mean[c] - source_prof.mean[c]).abs() < 0.02,
            "channel {c} mean did not align: got {}, want {}",
            post_prof.mean[c],
            source_prof.mean[c]
        );
        assert!(
            (post_prof.std[c] - source_prof.std[c]).abs() < 0.02,
            "channel {c} std did not align: got {}, want {}",
            post_prof.std[c],
            source_prof.std[c]
        );
    }

    // Bayesian shrinkage blend_alpha = 0.5 lands midway between shifted and source.
    let half_cal = VenueColorCalibrator::fit(source_prof, &shifted_frames, 0.5, 4.0).unwrap();
    let half_prof = VenueColorProfile::from_frames(&half_cal.apply_all(&shifted_frames).unwrap()).unwrap();
    for c in 0..3 {
        let mid = 0.5 * (shifted_prof.mean[c] + source_prof.mean[c]);
        assert!(
            (half_prof.mean[c] - mid).abs() < 0.025,
            "channel {c} shrunk mean {} not near midpoint {mid}",
            half_prof.mean[c]
        );
    }

    // max_gain clamping bounds per-channel gains strictly to [1/max_gain, max_gain].
    let clamped = VenueColorCalibrator::fit(source_prof, &shifted_frames, 1.0, 1.25).unwrap();
    for g in clamped.gain() {
        assert!((0.8 - 1e-6..=1.25 + 1e-6).contains(&g), "gain {g} outside [0.8, 1.25]");
    }

    // Flat/constant channel handling: no NaN/Inf, safe unit gain, mean aligned.
    let mut mixed_flat = make_test_image(32, 32, 3);
    for px in mixed_flat.data.as_chunks_mut::<3>().0 {
        px[1] = 32; // flat green channel
    }
    let flat_cal =
        VenueColorCalibrator::fit(source_prof, std::slice::from_ref(&mixed_flat), 1.0, 3.0).unwrap();
    assert_eq!(flat_cal.gain()[1], 1.0);
    assert!(flat_cal.gain().iter().all(|v| v.is_finite()));
    assert!(flat_cal.bias().iter().all(|v| v.is_finite()));
    let flat_out = flat_cal.apply(&mixed_flat).unwrap();
    let expected_g = (f64::from(source_prof.mean[1]) * 255.0 + 0.5) as u8;
    assert!((i16::from(flat_out.pixel(0, 0)[1]) - i16::from(expected_g)).abs() <= 1);

    // Error rejection on invalid configs and frames.
    assert!(VenueColorProfile::from_frames(&[]).is_err());
    assert!(VenueColorProfile::from_frames(&[Image { width: 0, height: 8, data: vec![] }]).is_err());
    assert!(VenueColorProfile::from_frames(&[Image { width: 4, height: 4, data: vec![0; 10] }]).is_err());
    assert!(VenueColorCalibrator::fit(source_prof, &[], 1.0, 2.0).is_err());
    for bad_alpha in [0.0, -0.2, 1.01, f32::NAN, f32::INFINITY] {
        assert!(VenueColorCalibrator::fit(source_prof, &source_frames, bad_alpha, 2.0).is_err());
    }
    for bad_gain in [0.99, 0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(VenueColorCalibrator::fit(source_prof, &source_frames, 1.0, bad_gain).is_err());
    }
    let bad_prof = VenueColorProfile { mean: [f32::NAN, 0.5, 0.5], std: [0.2; 3] };
    assert!(VenueColorCalibrator::fit(bad_prof, &source_frames, 1.0, 2.0).is_err());
    let bad_std_prof = VenueColorProfile { mean: [0.5; 3], std: [1.5, 0.2, 0.2] };
    assert!(VenueColorCalibrator::fit(bad_std_prof, &source_frames, 1.0, 2.0).is_err());
    assert!(cal.apply(&Image { width: 4, height: 4, data: vec![0; 3] }).is_err());
}

#[test]
fn venue_adapt_config_validation_and_serde() {
    let def = VenueAdaptConfig::default();
    def.validate().unwrap();
    let parsed: VenueAdaptConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(parsed, def);

    let custom = VenueAdaptConfig::default()
        .with_steps(5)
        .with_batch_size(2)
        .with_lr(5e-3)
        .with_anchor_l2(0.02)
        .with_min_conf_margin(0.1)
        .with_max_grad_norm(2.0)
        .with_adapt_dynamics(true);
    custom.validate().unwrap();
    let roundtrip: VenueAdaptConfig = serde_json::from_str(&serde_json::to_string(&custom).unwrap()).unwrap();
    assert_eq!(roundtrip, custom);

    assert!(VenueAdaptConfig::default().with_steps(0).validate().is_err());
    assert!(VenueAdaptConfig::default().with_steps(33).validate().is_err());
    assert!(VenueAdaptConfig::default().with_batch_size(0).validate().is_err());
    assert!(VenueAdaptConfig::default().with_batch_size(33).validate().is_err());
    for bad_lr in [0.0, -1e-3, f32::NAN, f32::INFINITY] {
        assert!(VenueAdaptConfig::default().with_lr(bad_lr).validate().is_err());
    }
    for bad_l2 in [-1e-4, f32::NAN, f32::INFINITY] {
        assert!(VenueAdaptConfig::default().with_anchor_l2(bad_l2).validate().is_err());
    }
    for bad_margin in [-0.01, 0.5, 0.75, f32::NAN, f32::INFINITY] {
        assert!(VenueAdaptConfig::default().with_min_conf_margin(bad_margin).validate().is_err());
    }
    for bad_clip in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(VenueAdaptConfig::default().with_max_grad_norm(bad_clip).validate().is_err());
    }
}

#[test]
fn adapt_group_norm_affine_pixel_reduces_entropy_preserves_non_gn_and_restores_bit_identically() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 801);
    let frames: Vec<Image> =
        (0..6u8).map(|i| make_shifted_warm_dark_image(&make_test_image(32, 32, i))).collect();

    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };
    let dets_before = model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert!(!dets_before.is_empty(), "low-conf probe should produce detections for bit-exact restore test");

    let snap = NormAffineSnapshot::capture(&model, false).unwrap();
    assert!(!snap.is_empty());
    let before_bits = snapshot_all_bits(&model);

    let cfg = VenueAdaptConfig::default().with_steps(4).with_batch_size(3).with_lr(5e-3);
    let report: VenueAdaptReport = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();

    assert_eq!(report.params_adapted, snap.len());
    assert_eq!(report.frames_used, frames.len());
    assert_eq!(report.steps_completed, 4);
    assert!(report.initial_entropy.is_finite() && report.final_entropy.is_finite());
    assert!(
        report.final_entropy < report.initial_entropy,
        "expected entropy decrease: final {} vs initial {}",
        report.final_entropy,
        report.initial_entropy
    );
    assert!(
        report.mean_param_shift_l2.is_finite() && report.mean_param_shift_l2 > 0.0,
        "expected positive finite param shift, got {}",
        report.mean_param_shift_l2
    );
    assert!(!model.is_training(), "eval mode should be preserved");

    // Non-GroupNorm parameters (conv, detect_head, dynamics, bridges, attn) must be bit-identical.
    let after_bits = snapshot_all_bits(&model);
    let mut gn_changed = 0usize;
    for ((name_b, bits_b), (name_a, bits_a)) in before_bits.iter().zip(&after_bits) {
        assert_eq!(name_b, name_a);
        if is_target_gn_param(name_b, false) {
            if bits_b != bits_a {
                gn_changed += 1;
            }
        } else {
            assert_eq!(bits_b, bits_a, "non-target parameter `{name_b}` was mutated by adaptation");
        }
    }
    assert!(gn_changed > 0, "at least one perception GroupNorm affine parameter must update");

    // Snapshot restore must bring EVERY parameter and detect_image back bit-identically.
    snap.restore(&mut model).unwrap();
    assert_eq!(snapshot_all_bits(&model), before_bits);
    let dets_restored = model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_detections_bits_eq(&dets_restored, &dets_before, "pixel restore detect_image");

    // Restoring into a mismatched model fails cleanly without mutating the target model.
    let other_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions: 4 });
    let mut other = FoloOmniModel::new(other_cfg, &mut Rng::seed(802)).unwrap();
    let other_before = snapshot_all_bits(&other);
    assert!(snap.restore(&mut other).is_err());
    assert_eq!(snapshot_all_bits(&other), other_before);
}

#[test]
fn adapt_group_norm_affine_active_margin_and_adapt_dynamics() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 811);
    // Elevate cls output biases so many anchors sit well above min_conf_margin (p >= 0.05).
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("detect_head.cls.") && name.ends_with(".out.bias") {
                p.fill_assign(-0.6).unwrap();
            }
        }
    }

    let frames: Vec<Image> = (0..4u8).map(|i| make_test_image(32, 32, i + 10)).collect();
    let snap_perc = NormAffineSnapshot::capture(&model, false).unwrap();
    let snap_dyn = NormAffineSnapshot::capture(&model, true).unwrap();
    assert!(snap_dyn.len() > snap_perc.len());
    let before_bits = snapshot_all_bits(&model);

    let cfg = VenueAdaptConfig::default()
        .with_steps(3)
        .with_batch_size(2)
        .with_lr(5e-3)
        .with_min_conf_margin(0.05)
        .with_adapt_dynamics(true);
    let report = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();

    assert_eq!(report.params_adapted, snap_dyn.len());
    assert!(report.final_entropy < report.initial_entropy);
    assert!(report.mean_param_shift_l2 > 0.0);

    let after_bits = snapshot_all_bits(&model);
    let mut dyn_gn_changed = 0usize;
    for ((name, bits_b), (_, bits_a)) in before_bits.iter().zip(&after_bits) {
        if is_target_gn_param(name, true) {
            if name.starts_with("dynamics.") && bits_b != bits_a {
                dyn_gn_changed += 1;
            }
        } else {
            assert_eq!(bits_b, bits_a, "non-target parameter `{name}` changed with adapt_dynamics=true");
        }
    }
    assert!(
        dyn_gn_changed > 0,
        "expected dynamics GroupNorm affine params to adapt when adapt_dynamics=true"
    );

    snap_dyn.restore(&mut model).unwrap();
    assert_eq!(snapshot_all_bits(&model), before_bits);
}

#[test]
fn adapt_group_norm_affine_transactional_rollback_on_invalid_input_inf_nan_and_step_overflow() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 821);
    // Set a non-trivial mix of requires_grad flags and leave model in eval mode.
    let mut expected_grad_flags = Vec::new();
    for (i, (name, p)) in model.named_parameters().into_iter().enumerate() {
        let flag = i % 3 == 0;
        p.set_requires_grad(flag);
        expected_grad_flags.push((name, flag));
    }
    model.eval();
    let before_bits = snapshot_all_bits(&model);
    let cfg = VenueAdaptConfig::default();

    // Invalid inputs must fail before mutating anything.
    assert!(adapt_group_norm_affine(&mut model, &[], &cfg).is_err());
    assert!(
        adapt_group_norm_affine(&mut model, &[Image { width: 32, height: 32, data: vec![0; 12] }], &cfg)
            .is_err()
    );
    assert!(adapt_group_norm_affine(&mut model, &[make_test_image(30, 32, 0)], &cfg).is_err());
    assert!(
        adapt_group_norm_affine(&mut model, &[make_test_image(32, 32, 0), make_test_image(64, 64, 1)], &cfg)
            .is_err()
    );

    assert_eq!(snapshot_all_bits(&model), before_bits);
    assert!(!model.is_training());
    for ((n_exp, f_exp), (n_got, p_got)) in expected_grad_flags.iter().zip(model.named_parameters()) {
        assert_eq!(n_exp, &n_got);
        assert_eq!(*f_exp, p_got.requires_grad(), "requires_grad drifted on `{n_got}`");
    }

    // Post-mutation rollback: step 0 commits huge finite weights, then step 1/shift check overflows
    // and must transactionally restore EVERY GroupNorm weight, requires_grad flag, and train() mode.
    model.train();
    let valid_frames = vec![make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let explode_cfg = VenueAdaptConfig::default()
        .with_steps(2)
        .with_batch_size(2)
        .with_lr(1e38)
        .with_max_grad_norm(1e38)
        .with_anchor_l2(1.0);
    assert!(
        adapt_group_norm_affine(&mut model, &valid_frames, &explode_cfg).is_err(),
        "expected overflow failure after live step-0 weight mutation"
    );
    assert!(model.is_training(), "original train() mode must be restored after post-mutation rollback");
    assert_eq!(snapshot_all_bits(&model), before_bits, "step-0 weight writes were not rolled back");
    for ((n_exp, f_exp), (n_got, p_got)) in expected_grad_flags.iter().zip(model.named_parameters()) {
        assert_eq!(n_exp, &n_got);
        assert_eq!(*f_exp, p_got.requires_grad(), "requires_grad drifted after post-mutation rollback");
    }

    // Poisoning P3 bias with +Inf or NaN while P4/P5 remain finite must be rejected before committing.
    let (_, cls_bias) =
        model.named_parameters().into_iter().find(|(n, _)| n == "detect_head.cls.p3.out.bias").unwrap();
    for bad_val in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        {
            let _ng = no_grad();
            cls_bias.fill_assign(bad_val).unwrap();
        }
        let before_bad_bits = snapshot_all_bits(&model);
        let err = adapt_group_norm_affine(&mut model, &valid_frames, &cfg);
        assert!(err.is_err(), "expected error when P3 cls bias is {bad_val}");
        assert!(model.is_training(), "original train() mode must be restored on {bad_val} rollback");
        assert_eq!(snapshot_all_bits(&model), before_bad_bits);
        for ((n_exp, f_exp), (n_got, p_got)) in expected_grad_flags.iter().zip(model.named_parameters()) {
            assert_eq!(n_exp, &n_got);
            assert_eq!(*f_exp, p_got.requires_grad(), "requires_grad not restored on `{n_got}`");
        }
    }
}

#[test]
fn restore_rejects_broadcast_view_before_writing_any_tensor() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 825);
    let snap = NormAffineSnapshot::capture(&model, false).unwrap();

    // Mutate an earlier GroupNorm weight so a partial write would visibly overwrite it,
    // and replace a later GroupNorm bias with a same-shape broadcast view (overlapping layout).
    let channels = model.neck.td4_proj.norm.bias.as_ref().unwrap().dims()[0];
    {
        let _ng = no_grad();
        let stem_w = model.encoder.stem_conv.as_ref().unwrap().norm.weight.as_ref().unwrap();
        stem_w.add_scalar(0.25).and_then(|v| stem_w.copy_from(&v)).unwrap();
    }
    let broadcast_bias = Tensor::full([1], 0.5).expand([channels]).unwrap();
    model.neck.td4_proj.norm.bias = Some(broadcast_bias);

    let before_bits = snapshot_all_bits(&model);
    let err = snap.restore(&mut model);
    assert!(err.is_err(), "restore must reject overlapping/broadcast view target");
    assert_eq!(
        snapshot_all_bits(&model),
        before_bits,
        "failed restore must leave every earlier GroupNorm tensor bit-identical"
    );
}

#[test]
fn adapt_works_inside_no_grad_o2o_and_reports_batch_size_invariant_entropy() {
    // 1. Inside an outer `with_no_grad`, adaptation still computes gradients and restores grad mode.
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 827);
    let frames: Vec<Image> =
        (0..4u8).map(|i| make_shifted_warm_dark_image(&make_test_image(32, 32, i + 3))).collect();
    let cfg = VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-3);
    let rep = with_no_grad(|| {
        assert!(!is_grad_enabled());
        let r = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();
        assert!(!is_grad_enabled(), "adapt_group_norm_affine must restore outer no_grad()");
        r
    });
    assert!(is_grad_enabled());
    assert!(rep.final_entropy < rep.initial_entropy);
    assert!(rep.mean_param_shift_l2 > 0.0);

    // 2. `initial_entropy` is invariant to `batch_size` even with mixed-confidence frames under margin > 0.
    let mut m1 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 828);
    {
        let _ng = no_grad();
        for (name, p) in m1.named_parameters() {
            if name.starts_with("detect_head.cls.") && name.ends_with(".out.bias") {
                p.fill_assign(-1.2).unwrap();
            }
        }
    }
    let mut m2 = m1.clone_weights().unwrap();
    let mixed_frames = vec![
        Image::new(32, 32, [0, 0, 0]),
        make_test_image(32, 32, 1),
        Image::new(32, 32, [255, 255, 255]),
        make_test_image(32, 32, 7),
    ];
    let r_b1 = adapt_group_norm_affine(
        &mut m1,
        &mixed_frames,
        &VenueAdaptConfig::default().with_steps(1).with_batch_size(1).with_min_conf_margin(0.25),
    )
    .unwrap();
    let r_b2 = adapt_group_norm_affine(
        &mut m2,
        &mixed_frames,
        &VenueAdaptConfig::default().with_steps(1).with_batch_size(2).with_min_conf_margin(0.25),
    )
    .unwrap();
    assert!(
        (r_b1.initial_entropy - r_b2.initial_entropy).abs() < 1e-5,
        "initial_entropy must be invariant to batch_size: b1={} vs b2={}",
        r_b1.initial_entropy,
        r_b2.initial_entropy
    );

    // 3. `HeadMode::O2o` exercises the O2O logit extraction branch cleanly.
    let mut o2o_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    o2o_cfg.o2o_head = true;
    let mut o2o_model = FoloOmniModel::new(o2o_cfg, &mut Rng::seed(829)).unwrap();
    o2o_model.detect_head.set_head_mode(HeadMode::O2o).unwrap();
    let o2o_snap = NormAffineSnapshot::capture(&o2o_model, false).unwrap();
    let o2o_before = snapshot_all_bits(&o2o_model);
    let o2o_rep = adapt_group_norm_affine(
        &mut o2o_model,
        &frames,
        &VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-3),
    )
    .unwrap();
    assert!(o2o_rep.final_entropy < o2o_rep.initial_entropy);
    assert!(o2o_rep.mean_param_shift_l2 > 0.0);
    o2o_snap.restore(&mut o2o_model).unwrap();
    assert_eq!(snapshot_all_bits(&o2o_model), o2o_before);
}

#[test]
fn adapt_group_norm_affine_latent_omni_model_keeps_vae_frozen() {
    let mut latent = make_tiny_latent_model(909);
    let frames: Vec<Image> = (0..2u8).map(|i| make_test_image(128, 128, i)).collect();

    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };
    let dets_before = latent.detect_image(&frames[0], &nms, 0.0).unwrap();

    let vae_before = snapshot_all_bits(latent.vae());
    let omni_before = snapshot_all_bits(latent.omni());
    let snap = NormAffineSnapshot::capture(&latent, false).unwrap();

    let cfg = VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-3);
    let report = adapt_group_norm_affine(&mut latent, &frames, &cfg).unwrap();

    assert_eq!(report.params_adapted, snap.len());
    assert_eq!(report.frames_used, frames.len());
    assert_eq!(report.steps_completed, 2);
    assert!(
        report.final_entropy < report.initial_entropy,
        "latent entropy did not decrease: {} vs {}",
        report.final_entropy,
        report.initial_entropy
    );
    assert!(report.mean_param_shift_l2 > 0.0 && report.mean_param_shift_l2.is_finite());

    // WorldVae must remain 100% bit-identical.
    assert_eq!(snapshot_all_bits(latent.vae()), vae_before, "WorldVae weights must stay frozen");

    // All non-GroupNorm omni parameters must remain bit-identical.
    for ((name, bits_b), (_, bits_a)) in omni_before.iter().zip(snapshot_all_bits(latent.omni())) {
        if !is_target_gn_param(name, false) {
            assert_eq!(*bits_b, bits_a, "non-target latent omni param `{name}` changed");
        }
    }

    // Restoring snapshot brings latent.detect_image back bit-identically.
    snap.restore(&mut latent).unwrap();
    assert_eq!(snapshot_all_bits(latent.omni()), omni_before);
    let dets_restored = latent.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_detections_bits_eq(&dets_restored, &dets_before, "latent restore detect_image");
}

#[test]
fn adapt_group_norm_affine_gpu_reduces_entropy_invalidates_plans_and_supports_f16() {
    let _plan_lock = common::gpu_plan_lock();
    let Some(dev) = gpu() else { return };
    let mut cpu_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 831);
    let mut gpu_model = cpu_model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();
    gpu_model.eval();

    let frames: Vec<Image> =
        (0..4u8).map(|i| make_shifted_warm_dark_image(&make_test_image(32, 32, i))).collect();
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };
    // Warm ForwardPlans with repeated detect_image calls before adaptation.
    let dets_before = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    let dets_warm = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_detections_bits_eq(&dets_warm, &dets_before, "gpu warm plan parity");

    let before_bits = snapshot_all_bits(&gpu_model);
    let snap = NormAffineSnapshot::capture(&gpu_model, false).unwrap();

    let cfg = VenueAdaptConfig::default().with_steps(3).with_batch_size(2).with_lr(5e-3);
    let cpu_rep = adapt_group_norm_affine(&mut cpu_model, &frames, &cfg).unwrap();
    let gpu_rep = adapt_group_norm_affine(&mut gpu_model, &frames, &cfg).unwrap();

    assert_eq!(gpu_rep.params_adapted, snap.len());
    assert!(gpu_rep.final_entropy < gpu_rep.initial_entropy);
    assert!(gpu_rep.mean_param_shift_l2 > 0.0 && gpu_rep.mean_param_shift_l2.is_finite());
    assert!(
        (gpu_rep.initial_entropy - cpu_rep.initial_entropy).abs() < 1e-3,
        "GPU vs CPU initial_entropy mismatch: {} vs {}",
        gpu_rep.initial_entropy,
        cpu_rep.initial_entropy
    );
    assert!(
        (gpu_rep.final_entropy - cpu_rep.final_entropy).abs() < 1e-3,
        "GPU vs CPU final_entropy mismatch: {} vs {}",
        gpu_rep.final_entropy,
        cpu_rep.final_entropy
    );

    // Cached ForwardPlans must reflect the adapted weights immediately.
    let dets_adapted = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_ne!(
        dets_adapted.iter().map(|d| d.score.to_bits()).collect::<Vec<_>>(),
        dets_before.iter().map(|d| d.score.to_bits()).collect::<Vec<_>>(),
        "cached GPU ForwardPlans must invalidate after GroupNorm adaptation"
    );

    for ((name, bits_b), (_, bits_a)) in before_bits.iter().zip(snapshot_all_bits(&gpu_model)) {
        if !is_target_gn_param(name, false) {
            assert_eq!(*bits_b, bits_a, "GPU non-target param `{name}` changed");
        }
    }

    snap.restore(&mut gpu_model).unwrap();
    assert_eq!(snapshot_all_bits(&gpu_model), before_bits);
    let dets_restored = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_detections_bits_eq(&dets_restored, &dets_before, "gpu restore detect_image");

    // F16 adaptation on GPU using F32 master accumulation + bit-exact F16 restore.
    if folo_gpu::GpuContext::shared().is_ok_and(|c| c.summary().shader_f16) {
        let mut f16_model = cpu_model.clone_weights().unwrap();
        f16_model.to_dtype(DType::F16).unwrap();
        f16_model.to_device(dev).unwrap();
        f16_model.eval();
        let f16_snap = NormAffineSnapshot::capture(&f16_model, false).unwrap();
        let f16_before = snapshot_all_bits(&f16_model);
        let f16_rep = adapt_group_norm_affine(
            &mut f16_model,
            &frames,
            &VenueAdaptConfig::default().with_steps(4).with_batch_size(2).with_lr(5e-3),
        )
        .unwrap();
        assert!(f16_rep.final_entropy < f16_rep.initial_entropy);
        assert!(f16_rep.mean_param_shift_l2 > 0.0 && f16_rep.mean_param_shift_l2.is_finite());
        f16_snap.restore(&mut f16_model).unwrap();
        assert_eq!(snapshot_all_bits(&f16_model), f16_before);
    }
}
