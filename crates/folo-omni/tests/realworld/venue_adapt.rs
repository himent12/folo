//! Integration tests for unsupervised test-time venue adaptation (`VenueColorProfile`,
//! `VenueColorCalibrator`, `VenueAdaptConfig`, `NormAffineSnapshot`, `VenueAdaptReport`,
//! and `adapt_group_norm_affine`).

use crate::common::*;
use folo_core::{DType, Tensor, is_grad_enabled, no_grad, with_no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_omni::{
    NormAffineSnapshot, OmniModelConfig, OmniScale, VenueAdaptConfig, VenueColorCalibrator,
    VenueColorProfile, adapt_group_norm_affine,
};
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsConfig;
use folo_world::WorldActionConfig;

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
    matches!(parent.rsplit('.').next().unwrap_or(""), "norm" | "norm1" | "norm2" | "out_norm")
}

fn make_shifted_warm_dark_image(src: &Image) -> Image {
    let mut data = Vec::with_capacity(src.data.len());
    for rgb in src.data.as_chunks::<3>().0 {
        data.extend_from_slice(&[
            ((f32::from(rgb[0]) * 0.55 + 24.0).clamp(0.0, 255.0)) as u8,
            ((f32::from(rgb[1]) * 0.45 + 10.0).clamp(0.0, 255.0)) as u8,
            ((f32::from(rgb[2]) * 0.35 + 4.0).clamp(0.0, 255.0)) as u8,
        ]);
    }
    Image { width: src.width, height: src.height, data }
}

fn assert_grad_flags(model: &dyn Module, expected: &[(String, bool)], label: &str) {
    for ((n_exp, f_exp), (n_got, p_got)) in expected.iter().zip(model.named_parameters()) {
        assert_eq!((n_exp.as_str(), *f_exp), (n_got.as_str(), p_got.requires_grad()), "{label} `{n_got}`");
    }
}

#[test]
fn photometric_profile_and_calibrator_identity_shift_flat_and_errors() {
    let neutral = VenueColorProfile::neutral();
    assert_eq!((neutral.mean, neutral.std), ([0.5; 3], [0.25; 3]));
    assert_json_omits_and_roundtrips(&neutral, &[]);

    let source_frames = test_frames(32, 32, 6);
    let source_prof = VenueColorProfile::from_frames(&source_frames).unwrap();
    for c in 0..3 {
        assert!(
            source_prof.mean[c] > 0.2
                && source_prof.mean[c] < 0.8
                && source_prof.std[c] > 0.15
                && source_prof.std[c] < 0.45
        );
    }

    let id_cal = VenueColorCalibrator::fit(source_prof, &source_frames, 1.0, 2.5).unwrap();
    assert_eq!((id_cal.gain(), id_cal.bias()), ([1.0; 3], [0.0; 3]));
    assert_eq!(id_cal.apply_all(&source_frames).unwrap(), source_frames);
    assert!(id_cal.apply_all(&[]).unwrap().is_empty());

    let shifted_frames: Vec<Image> = source_frames.iter().map(make_shifted_warm_dark_image).collect();
    let shifted_prof = VenueColorProfile::from_frames(&shifted_frames).unwrap();
    let pre_mean_err: f32 =
        (0..3).map(|c| (shifted_prof.mean[c] - source_prof.mean[c]).abs()).sum::<f32>() / 3.0;
    let pre_std_err: f32 =
        (0..3).map(|c| (shifted_prof.std[c] - source_prof.std[c]).abs()).sum::<f32>() / 3.0;
    assert!(pre_mean_err > 0.15 && pre_std_err > 0.10);

    let cal = VenueColorCalibrator::fit(source_prof, &shifted_frames, 1.0, 4.0).unwrap();
    let calibrated = cal.apply_all(&shifted_frames).unwrap();
    assert_eq!(cal.apply_all(&shifted_frames).unwrap(), calibrated);
    let post_prof = VenueColorProfile::from_frames(&calibrated).unwrap();
    for c in 0..3 {
        assert!(
            (post_prof.mean[c] - source_prof.mean[c]).abs() < 0.02
                && (post_prof.std[c] - source_prof.std[c]).abs() < 0.02
        );
    }

    let half_prof = VenueColorProfile::from_frames(
        &VenueColorCalibrator::fit(source_prof, &shifted_frames, 0.5, 4.0)
            .unwrap()
            .apply_all(&shifted_frames)
            .unwrap(),
    )
    .unwrap();
    for c in 0..3 {
        assert!((half_prof.mean[c] - 0.5 * (shifted_prof.mean[c] + source_prof.mean[c])).abs() < 0.025);
    }

    let clamped = VenueColorCalibrator::fit(source_prof, &shifted_frames, 1.0, 1.25).unwrap();
    assert!(clamped.gain().iter().all(|g| (0.8 - 1e-6..=1.25 + 1e-6).contains(g)));

    let mut mixed_flat = make_test_image(32, 32, 3);
    for px in mixed_flat.data.as_chunks_mut::<3>().0 {
        px[1] = 32;
    }
    let flat_cal =
        VenueColorCalibrator::fit(source_prof, std::slice::from_ref(&mixed_flat), 1.0, 3.0).unwrap();
    assert!(
        flat_cal.gain()[1] == 1.0
            && flat_cal.gain().iter().all(|v| v.is_finite())
            && flat_cal.bias().iter().all(|v| v.is_finite())
    );
    let flat_out = flat_cal.apply(&mixed_flat).unwrap();
    let expected_g = (f64::from(source_prof.mean[1]) * 255.0 + 0.5) as u8;
    assert!((i16::from(flat_out.pixel(0, 0)[1]) - i16::from(expected_g)).abs() <= 1);

    assert!(VenueColorProfile::from_frames(&[]).is_err());
    for bad in [Image { width: 0, height: 8, data: vec![] }, Image { width: 4, height: 4, data: vec![0; 10] }]
    {
        assert!(VenueColorProfile::from_frames(&[bad]).is_err());
    }
    assert!(VenueColorCalibrator::fit(source_prof, &[], 1.0, 2.0).is_err());
    for bad_alpha in [0.0, -0.2, 1.01, f32::NAN, f32::INFINITY] {
        assert!(VenueColorCalibrator::fit(source_prof, &source_frames, bad_alpha, 2.0).is_err());
    }
    for bad_gain in [0.99, 0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(VenueColorCalibrator::fit(source_prof, &source_frames, 1.0, bad_gain).is_err());
    }
    for bad_prof in [
        VenueColorProfile { mean: [f32::NAN, 0.5, 0.5], std: [0.2; 3] },
        VenueColorProfile { mean: [0.5; 3], std: [1.5, 0.2, 0.2] },
    ] {
        assert!(VenueColorCalibrator::fit(bad_prof, &source_frames, 1.0, 2.0).is_err());
    }
    assert!(cal.apply(&Image { width: 4, height: 4, data: vec![0; 3] }).is_err());
}

#[test]
fn venue_adapt_config_validation_and_serde() {
    let def = VenueAdaptConfig::default();
    def.validate().unwrap();
    assert_eq!(serde_json::from_str::<VenueAdaptConfig>("{}").unwrap(), def);

    let custom = VenueAdaptConfig::default()
        .with_steps(5)
        .with_batch_size(2)
        .with_lr(5e-3)
        .with_anchor_l2(0.02)
        .with_min_conf_margin(0.1)
        .with_max_grad_norm(2.0)
        .with_adapt_dynamics(true);
    custom.validate().unwrap();
    assert_json_omits_and_roundtrips(&custom, &[]);

    for bad in [
        VenueAdaptConfig::default().with_steps(0),
        VenueAdaptConfig::default().with_steps(33),
        VenueAdaptConfig::default().with_batch_size(0),
        VenueAdaptConfig::default().with_batch_size(33),
        VenueAdaptConfig::default().with_lr(0.0),
        VenueAdaptConfig::default().with_lr(-1e-3),
        VenueAdaptConfig::default().with_lr(f32::NAN),
        VenueAdaptConfig::default().with_lr(f32::INFINITY),
        VenueAdaptConfig::default().with_anchor_l2(-1e-4),
        VenueAdaptConfig::default().with_anchor_l2(f32::NAN),
        VenueAdaptConfig::default().with_anchor_l2(f32::INFINITY),
        VenueAdaptConfig::default().with_min_conf_margin(-0.01),
        VenueAdaptConfig::default().with_min_conf_margin(0.5),
        VenueAdaptConfig::default().with_min_conf_margin(0.75),
        VenueAdaptConfig::default().with_min_conf_margin(f32::NAN),
        VenueAdaptConfig::default().with_min_conf_margin(f32::INFINITY),
        VenueAdaptConfig::default().with_max_grad_norm(0.0),
        VenueAdaptConfig::default().with_max_grad_norm(-1.0),
        VenueAdaptConfig::default().with_max_grad_norm(f32::NAN),
        VenueAdaptConfig::default().with_max_grad_norm(f32::INFINITY),
    ] {
        assert!(bad.validate().is_err());
    }
}

#[test]
fn adapt_group_norm_affine_pixel_reduces_entropy_preserves_non_gn_and_restores_bit_identically() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 801);
    let frames: Vec<Image> = test_frames(32, 32, 6).iter().map(make_shifted_warm_dark_image).collect();
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };
    let dets_before = model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert!(!dets_before.is_empty());

    let snap = NormAffineSnapshot::capture(&model, false).unwrap();
    assert!(!snap.is_empty());
    let before_bits = snapshot_param_bits(&model);

    let cfg = VenueAdaptConfig::default().with_steps(4).with_batch_size(3).with_lr(5e-3);
    let report = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();
    assert_eq!(
        (report.params_adapted, report.frames_used, report.steps_completed),
        (snap.len(), frames.len(), 4)
    );
    assert!(
        report.initial_entropy.is_finite()
            && report.final_entropy.is_finite()
            && report.final_entropy < report.initial_entropy
            && report.mean_param_shift_l2.is_finite()
            && report.mean_param_shift_l2 > 0.0
            && !model.is_training()
    );

    let changed = assert_only_matching_params_changed(
        &before_bits,
        &snapshot_param_bits(&model),
        |n| is_target_gn_param(n, false),
        "pixel",
    );
    assert!(changed > 0);

    snap.restore(&mut model).unwrap();
    assert_eq!(snapshot_param_bits(&model), before_bits);
    assert_detections_bits_eq(
        &model.detect_image(&frames[0], &nms, 0.0).unwrap(),
        &dets_before,
        "pixel restore",
    );

    let mut other = new_model(
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions: 4 }),
        802,
    );
    let other_before = snapshot_param_bits(&other);
    assert!(snap.restore(&mut other).is_err());
    assert_eq!(snapshot_param_bits(&other), other_before);
}

#[test]
fn adapt_group_norm_affine_active_margin_and_adapt_dynamics() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 811);
    boost_cls_bias(&model, -0.6);

    let frames = test_images(32, 32, &[10, 11, 12, 13]);
    let snap_perc = NormAffineSnapshot::capture(&model, false).unwrap();
    let snap_dyn = NormAffineSnapshot::capture(&model, true).unwrap();
    assert!(snap_dyn.len() > snap_perc.len());
    let before_bits = snapshot_param_bits(&model);

    let cfg = VenueAdaptConfig::default()
        .with_steps(3)
        .with_batch_size(2)
        .with_lr(5e-3)
        .with_min_conf_margin(0.05)
        .with_adapt_dynamics(true);
    let report = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();
    assert!(
        report.params_adapted == snap_dyn.len()
            && report.final_entropy < report.initial_entropy
            && report.mean_param_shift_l2 > 0.0
    );

    let after_bits = snapshot_param_bits(&model);
    assert_only_matching_params_changed(&before_bits, &after_bits, |n| is_target_gn_param(n, true), "dyn");
    let dyn_changed = before_bits
        .iter()
        .zip(&after_bits)
        .filter(|((n, b), (_, a))| is_target_gn_param(n, true) && n.starts_with("dynamics.") && b != a)
        .count();
    assert!(dyn_changed > 0);

    snap_dyn.restore(&mut model).unwrap();
    assert_eq!(snapshot_param_bits(&model), before_bits);
}

#[test]
fn adapt_group_norm_affine_transactional_rollback_on_invalid_input_inf_nan_and_step_overflow() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 821);
    let expected_grad_flags: Vec<(String, bool)> = model
        .named_parameters()
        .into_iter()
        .enumerate()
        .map(|(i, (name, p))| {
            let flag = i % 3 == 0;
            p.set_requires_grad(flag);
            (name, flag)
        })
        .collect();
    model.eval();
    let before_bits = snapshot_param_bits(&model);
    let cfg = VenueAdaptConfig::default();

    assert!(adapt_group_norm_affine(&mut model, &[], &cfg).is_err());
    for bad in [
        vec![Image { width: 32, height: 32, data: vec![0; 12] }],
        vec![make_test_image(30, 32, 0)],
        vec![make_test_image(32, 32, 0), make_test_image(64, 64, 1)],
    ] {
        assert!(adapt_group_norm_affine(&mut model, &bad, &cfg).is_err());
    }
    assert_eq!(snapshot_param_bits(&model), before_bits);
    assert!(!model.is_training());
    assert_grad_flags(&model, &expected_grad_flags, "invalid input");

    model.train();
    let valid_frames = test_images(32, 32, &[1, 2]);
    let explode_cfg = VenueAdaptConfig::default()
        .with_steps(2)
        .with_batch_size(2)
        .with_lr(1e38)
        .with_max_grad_norm(1e38)
        .with_anchor_l2(1.0);
    assert!(adapt_group_norm_affine(&mut model, &valid_frames, &explode_cfg).is_err());
    assert!(model.is_training() && snapshot_param_bits(&model) == before_bits);
    assert_grad_flags(&model, &expected_grad_flags, "post-mutation rollback");

    let cls_bias = find_param(&model, "detect_head.cls.p3.out.bias");
    for bad_val in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        {
            let _ng = no_grad();
            cls_bias.fill_assign(bad_val).unwrap();
        }
        let before_bad = snapshot_param_bits(&model);
        assert!(adapt_group_norm_affine(&mut model, &valid_frames, &cfg).is_err());
        assert!(model.is_training() && snapshot_param_bits(&model) == before_bad);
        assert_grad_flags(&model, &expected_grad_flags, "poisoned bias");
    }
}

#[test]
fn restore_rejects_broadcast_view_before_writing_any_tensor() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 825);
    let snap = NormAffineSnapshot::capture(&model, false).unwrap();
    let channels = model.neck.td4_proj.norm.bias.as_ref().unwrap().dims()[0];
    {
        let _ng = no_grad();
        let stem_w = model.encoder.stem_conv.as_ref().unwrap().norm.weight.as_ref().unwrap();
        stem_w.add_scalar(0.25).and_then(|v| stem_w.copy_from(&v)).unwrap();
    }
    model.neck.td4_proj.norm.bias = Some(Tensor::full([1], 0.5).expand([channels]).unwrap());
    let before_bits = snapshot_param_bits(&model);
    assert!(snap.restore(&mut model).is_err());
    assert_eq!(snapshot_param_bits(&model), before_bits);
}

#[test]
fn adapt_works_inside_no_grad_o2o_and_reports_batch_size_invariant_entropy() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 827);
    let frames: Vec<Image> =
        test_images(32, 32, &[3, 4, 5, 6]).iter().map(make_shifted_warm_dark_image).collect();
    let cfg = VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-3);
    let rep = with_no_grad(|| {
        assert!(!is_grad_enabled());
        let r = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();
        assert!(!is_grad_enabled());
        r
    });
    assert!(is_grad_enabled() && rep.final_entropy < rep.initial_entropy && rep.mean_param_shift_l2 > 0.0);

    let mut m1 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 828);
    boost_cls_bias(&m1, -1.2);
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
    assert!((r_b1.initial_entropy - r_b2.initial_entropy).abs() < 1e-5);

    let mut o2o_model = new_model(tiny_disc_cfg([32, 32], 3, 2, 4).with_o2o_head(true), 829);
    o2o_model.detect_head.set_head_mode(HeadMode::O2o).unwrap();
    let o2o_snap = NormAffineSnapshot::capture(&o2o_model, false).unwrap();
    let o2o_before = snapshot_param_bits(&o2o_model);
    let o2o_rep = adapt_group_norm_affine(&mut o2o_model, &frames, &cfg).unwrap();
    assert!(o2o_rep.final_entropy < o2o_rep.initial_entropy && o2o_rep.mean_param_shift_l2 > 0.0);
    o2o_snap.restore(&mut o2o_model).unwrap();
    assert_eq!(snapshot_param_bits(&o2o_model), o2o_before);
}

#[test]
fn adapt_group_norm_affine_latent_omni_model_keeps_vae_frozen() {
    let mut latent = make_tiny_latent_model(909);
    let frames = test_frames(128, 128, 2);
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };
    let dets_before = latent.detect_image(&frames[0], &nms, 0.0).unwrap();

    let (vae_before, omni_before) = (snapshot_param_bits(latent.vae()), snapshot_param_bits(latent.omni()));
    let snap = NormAffineSnapshot::capture(&latent, false).unwrap();
    let report = adapt_group_norm_affine(
        &mut latent,
        &frames,
        &VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-3),
    )
    .unwrap();
    assert_eq!(
        (report.params_adapted, report.frames_used, report.steps_completed),
        (snap.len(), frames.len(), 2)
    );
    assert!(
        report.final_entropy < report.initial_entropy
            && report.mean_param_shift_l2 > 0.0
            && report.mean_param_shift_l2.is_finite()
    );
    assert_eq!(snapshot_param_bits(latent.vae()), vae_before);
    assert_only_matching_params_changed(
        &omni_before,
        &snapshot_param_bits(latent.omni()),
        |n| is_target_gn_param(n, false),
        "latent",
    );

    snap.restore(&mut latent).unwrap();
    assert_eq!(snapshot_param_bits(latent.omni()), omni_before);
    assert_detections_bits_eq(
        &latent.detect_image(&frames[0], &nms, 0.0).unwrap(),
        &dets_before,
        "latent restore",
    );
}

#[test]
fn adapt_group_norm_affine_gpu_reduces_entropy_invalidates_plans_and_supports_f16() {
    let _plan_lock = gpu_plan_lock();
    let Some(dev) = gpu() else { return };
    let mut cpu_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 831);
    let mut gpu_model = clone_eval_on(&cpu_model, dev, DType::F32);

    let frames: Vec<Image> = test_frames(32, 32, 4).iter().map(make_shifted_warm_dark_image).collect();
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };
    let dets_before = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_detections_bits_eq(
        &gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap(),
        &dets_before,
        "gpu warm plan",
    );

    let before_bits = snapshot_param_bits(&gpu_model);
    let snap = NormAffineSnapshot::capture(&gpu_model, false).unwrap();
    let cfg = VenueAdaptConfig::default().with_steps(3).with_batch_size(2).with_lr(5e-3);
    let (cpu_rep, gpu_rep) = (
        adapt_group_norm_affine(&mut cpu_model, &frames, &cfg).unwrap(),
        adapt_group_norm_affine(&mut gpu_model, &frames, &cfg).unwrap(),
    );
    assert!(
        gpu_rep.params_adapted == snap.len()
            && gpu_rep.final_entropy < gpu_rep.initial_entropy
            && gpu_rep.mean_param_shift_l2 > 0.0
            && gpu_rep.mean_param_shift_l2.is_finite()
            && (gpu_rep.initial_entropy - cpu_rep.initial_entropy).abs() < 1e-3
            && (gpu_rep.final_entropy - cpu_rep.final_entropy).abs() < 1e-3
    );

    let dets_adapted = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_ne!(
        dets_adapted.iter().map(|d| d.score.to_bits()).collect::<Vec<_>>(),
        dets_before.iter().map(|d| d.score.to_bits()).collect::<Vec<_>>()
    );
    assert_only_matching_params_changed(
        &before_bits,
        &snapshot_param_bits(&gpu_model),
        |n| is_target_gn_param(n, false),
        "gpu",
    );

    snap.restore(&mut gpu_model).unwrap();
    assert_eq!(snapshot_param_bits(&gpu_model), before_bits);
    assert_detections_bits_eq(
        &gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap(),
        &dets_before,
        "gpu restore",
    );

    if gpu_supports_f16(dev) {
        let mut f16_model = clone_eval_on(&cpu_model, dev, DType::F16);
        let f16_snap = NormAffineSnapshot::capture(&f16_model, false).unwrap();
        let f16_before = snapshot_param_bits(&f16_model);
        let f16_rep = adapt_group_norm_affine(
            &mut f16_model,
            &frames,
            &VenueAdaptConfig::default().with_steps(4).with_batch_size(2).with_lr(5e-3),
        )
        .unwrap();
        assert!(
            f16_rep.final_entropy < f16_rep.initial_entropy
                && f16_rep.mean_param_shift_l2 > 0.0
                && f16_rep.mean_param_shift_l2.is_finite()
        );
        f16_snap.restore(&mut f16_model).unwrap();
        assert_eq!(snapshot_param_bits(&f16_model), f16_before);
    }
}
