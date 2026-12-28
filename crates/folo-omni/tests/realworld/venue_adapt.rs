//! Integration tests for unsupervised test-time venue adaptation (`VenueColorProfile`,
//! `VenueColorCalibrator`, `VenueAdaptConfig`, `NormAffineSnapshot`, `VenueAdaptReport`,
//! and `adapt_group_norm_affine`).

use crate::common::{prelude::*, *};
use folo_core::{is_grad_enabled, with_no_grad};
use folo_vision::model::HeadMode;

fn adapt_cfg(steps: usize, batch: usize, lr: f32) -> VenueAdaptConfig {
    VenueAdaptConfig::default().with_steps(steps).with_batch_size(batch).with_lr(lr)
}

fn adapt_nms() -> NmsConfig {
    NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() }
}

fn assert_adapt_report_improved(rep: &VenueAdaptReport, params: usize, frames: usize, steps: usize) {
    assert_eq!((rep.params_adapted, rep.frames_used, rep.steps_completed), (params, frames, steps));
    assert!(
        rep.initial_entropy.is_finite()
            && rep.final_entropy < rep.initial_entropy
            && rep.final_entropy.is_finite()
            && rep.mean_param_shift_l2.is_finite()
            && rep.mean_param_shift_l2 > 0.0
    );
}

fn assert_adapt_and_restore<M: OmniModel>(
    model: &mut M,
    frames: &[Image],
    cfg: &VenueAdaptConfig,
    dets_check: Option<(&NmsConfig, &[Detection])>,
    label: &str,
    mut after_adapt: impl FnMut(&M, &[(String, Vec<u32>)], &[(String, Vec<u32>)]),
) -> VenueAdaptReport {
    let snap = NormAffineSnapshot::capture(model, cfg.adapt_dynamics).unwrap();
    assert!(!snap.is_empty());
    let before = snapshot_param_bits(model.omni_model());
    let rep = adapt_group_norm_affine(model, frames, cfg).unwrap();
    assert_adapt_report_improved(&rep, snap.len(), frames.len(), cfg.steps);
    let after = snapshot_param_bits(model.omni_model());
    let changed = assert_only_matching_params_changed(
        &before,
        &after,
        |n| is_target_gn_param(n, cfg.adapt_dynamics),
        label,
    );
    assert!(changed > 0);
    after_adapt(model, &before, &after);
    snap.restore(model).unwrap();
    assert_eq!(snapshot_param_bits(model.omni_model()), before);
    if let Some((nms, dets_before)) = dets_check {
        assert_detections_bits_eq(&model.detect_image(&frames[0], nms, 0.0).unwrap(), dets_before, label);
    }
    rep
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

    assert!(
        VenueColorProfile::from_frames(&[]).is_err()
            && VenueColorCalibrator::fit(source_prof, &[], 1.0, 2.0).is_err()
    );
    for bad in [Image { width: 0, height: 8, data: vec![] }, Image { width: 4, height: 4, data: vec![0; 10] }]
    {
        assert!(VenueColorProfile::from_frames(&[bad]).is_err());
    }
    for v in [0.0, -0.2, 1.01, f32::NAN, f32::INFINITY] {
        assert!(VenueColorCalibrator::fit(source_prof, &source_frames, v, 2.0).is_err());
    }
    for v in [0.99, 0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(VenueColorCalibrator::fit(source_prof, &source_frames, 1.0, v).is_err());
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

    let custom = adapt_cfg(5, 2, 5e-3)
        .with_anchor_l2(0.02)
        .with_min_conf_margin(0.1)
        .with_max_grad_norm(2.0)
        .with_adapt_dynamics(true);
    custom.validate().unwrap();
    assert_json_omits_and_roundtrips(&custom, &[]);

    for s in [0, 33] {
        assert!(
            def.clone().with_steps(s).validate().is_err()
                && def.clone().with_batch_size(s).validate().is_err()
        );
    }
    check_bad_f32(
        &def,
        VenueAdaptConfig::validate,
        &[
            (|c, v| c.lr = v, &[0.0, -1e-3, f32::NAN, f32::INFINITY]),
            (|c, v| c.max_grad_norm = v, &[0.0, -1e-3, f32::NAN, f32::INFINITY]),
            (|c, v| c.anchor_l2 = v, &[-1e-4, f32::NAN, f32::INFINITY]),
            (|c, v| c.min_conf_margin = v, &[-0.01, 0.5, 0.75, f32::NAN, f32::INFINITY]),
        ],
    );
}

#[test]
fn adapt_group_norm_affine_pixel_reduces_entropy_preserves_non_gn_and_restores_bit_identically() {
    let mut model = make_tiny_model(disc_act(4), 2, 0, false, 801);
    let frames: Vec<Image> = test_frames(32, 32, 6).iter().map(make_shifted_warm_dark_image).collect();
    let nms = adapt_nms();
    let dets_before = model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert!(!dets_before.is_empty());

    let snap = NormAffineSnapshot::capture(&model, false).unwrap();
    let cfg = adapt_cfg(4, 3, 5e-3);
    assert_adapt_and_restore(&mut model, &frames, &cfg, Some((&nms, &dets_before)), "pixel", |m, _, _| {
        assert!(!m.is_training());
    });

    let mut other = new_model(OmniModelConfig::new(OmniScale::Nano, [32, 32], 3, 2, disc_act(4)), 802);
    let other_before = snapshot_param_bits(&other);
    assert!(snap.restore(&mut other).is_err() && snapshot_param_bits(&other) == other_before);

    // Broadcast view rejection before writing any tensor.
    let mut mb = make_tiny_model(disc_act(4), 2, 0, false, 825);
    let bsnap = NormAffineSnapshot::capture(&mb, false).unwrap();
    let ch = mb.neck.td4_proj.norm.bias.as_ref().unwrap().dims()[0];
    let stem_w = mb.encoder.stem_conv.as_ref().unwrap().norm.weight.as_ref().unwrap();
    copy_no_grad(stem_w, &stem_w.add_scalar(0.25).unwrap());
    mb.neck.td4_proj.norm.bias = Some(Tensor::full([1], 0.5).expand([ch]).unwrap());
    let b_before = snapshot_param_bits(&mb);
    assert!(bsnap.restore(&mut mb).is_err() && snapshot_param_bits(&mb) == b_before);

    // LatentOmniModel adaptation keeps VAE frozen.
    let mut latent = make_tiny_latent_model(909);
    let lframes = test_frames(128, 128, 2);
    let ldets = latent.detect_image(&lframes[0], &nms, 0.0).unwrap();
    let vae_before = snapshot_param_bits(latent.vae());
    assert_adapt_and_restore(
        &mut latent,
        &lframes,
        &adapt_cfg(2, 2, 5e-3),
        Some((&nms, &ldets)),
        "latent",
        |m, _, _| assert_eq!(snapshot_param_bits(m.vae()), vae_before),
    );
}

#[test]
fn adapt_group_norm_affine_active_margin_and_adapt_dynamics() {
    let mut model = make_tiny_model(disc_act(4), 2, 8, false, 811);
    boost_cls_bias(&model, -0.6);
    let frames = test_images(32, 32, &[10, 11, 12, 13]);
    assert!(
        NormAffineSnapshot::capture(&model, true).unwrap().len()
            > NormAffineSnapshot::capture(&model, false).unwrap().len()
    );
    let cfg = adapt_cfg(3, 2, 5e-3).with_min_conf_margin(0.05).with_adapt_dynamics(true);
    assert_adapt_and_restore(&mut model, &frames, &cfg, None, "dyn", |_, before, after| {
        let dyn_changed = before
            .iter()
            .zip(after)
            .filter(|((n, b), (_, a))| is_target_gn_param(n, true) && n.starts_with("dynamics.") && b != a)
            .count();
        assert!(dyn_changed > 0);
    });
}

#[test]
fn adapt_group_norm_affine_transactional_rollback_on_invalid_input_inf_nan_and_step_overflow() {
    let mut model = make_tiny_model(disc_act(4), 2, 0, false, 821);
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
    let explode_cfg = adapt_cfg(2, 2, 1e38).with_max_grad_norm(1e38).with_anchor_l2(1.0);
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
fn adapt_works_inside_no_grad_o2o_and_reports_batch_size_invariant_entropy() {
    let mut model = make_tiny_model(disc_act(4), 2, 0, false, 827);
    let frames: Vec<Image> =
        test_images(32, 32, &[3, 4, 5, 6]).iter().map(make_shifted_warm_dark_image).collect();
    let cfg = adapt_cfg(2, 2, 5e-3);
    let rep = with_no_grad(|| {
        assert!(!is_grad_enabled());
        let r = adapt_group_norm_affine(&mut model, &frames, &cfg).unwrap();
        assert!(!is_grad_enabled());
        r
    });
    assert!(is_grad_enabled() && rep.final_entropy < rep.initial_entropy && rep.mean_param_shift_l2 > 0.0);

    let mut m1 = make_tiny_model(disc_act(4), 2, 0, false, 828);
    boost_cls_bias(&m1, -1.2);
    let mut m2 = m1.clone_weights().unwrap();
    let mixed_frames = vec![
        Image::new(32, 32, [0, 0, 0]),
        make_test_image(32, 32, 1),
        Image::new(32, 32, [255, 255, 255]),
        make_test_image(32, 32, 7),
    ];
    let c_bm = VenueAdaptConfig::default().with_steps(1).with_min_conf_margin(0.25);
    let r_b1 = adapt_group_norm_affine(&mut m1, &mixed_frames, &c_bm.clone().with_batch_size(1)).unwrap();
    let r_b2 = adapt_group_norm_affine(&mut m2, &mixed_frames, &c_bm.with_batch_size(2)).unwrap();
    assert!((r_b1.initial_entropy - r_b2.initial_entropy).abs() < 1e-5);

    let mut o2o_model = new_model(tiny_disc_cfg([32, 32], 3, 2, 4).with_o2o_head(true), 829);
    o2o_model.detect_head.set_head_mode(HeadMode::O2o).unwrap();
    assert_adapt_and_restore(&mut o2o_model, &frames, &cfg, None, "o2o", |_, _, _| {});
}

#[test]
fn adapt_group_norm_affine_gpu_reduces_entropy_invalidates_plans_and_supports_f16() {
    let _plan_lock = gpu_plan_lock();
    let Some(dev) = gpu() else { return };
    let mut cpu_model = make_tiny_model(disc_act(4), 2, 0, false, 831);
    let mut gpu_model = clone_eval_on(&cpu_model, dev, DType::F32);

    let frames: Vec<Image> = test_frames(32, 32, 4).iter().map(make_shifted_warm_dark_image).collect();
    let nms = adapt_nms();
    let dets_before = gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_detections_bits_eq(&gpu_model.detect_image(&frames[0], &nms, 0.0).unwrap(), &dets_before, "warm");

    let cfg = adapt_cfg(3, 2, 5e-3);
    let cpu_rep = adapt_group_norm_affine(&mut cpu_model, &frames, &cfg).unwrap();
    let gpu_rep = assert_adapt_and_restore(
        &mut gpu_model,
        &frames,
        &cfg,
        Some((&nms, &dets_before)),
        "gpu",
        |m, _, _| {
            let dets_a = m.detect_image(&frames[0], &nms, 0.0).unwrap();
            let scores = |ds: &[Detection]| ds.iter().map(|d| d.score.to_bits()).collect::<Vec<_>>();
            assert_ne!(scores(&dets_a), scores(&dets_before));
        },
    );
    assert!(
        (gpu_rep.initial_entropy - cpu_rep.initial_entropy).abs() < 1e-3
            && (gpu_rep.final_entropy - cpu_rep.final_entropy).abs() < 1e-3
    );

    if gpu_supports_f16(dev) {
        let mut f16_model = clone_eval_on(&cpu_model, dev, DType::F16);
        assert_adapt_and_restore(&mut f16_model, &frames, &adapt_cfg(4, 2, 5e-3), None, "f16", |_, _, _| {});
    }
}
