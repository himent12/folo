//! Integration tests for unsupervised test-time venue adaptation (`VenueColorProfile`,
//! `VenueColorCalibrator`, `VenueAdaptConfig`, `NormAffineSnapshot`, `VenueAdaptReport`,
//! and `adapt_group_norm_affine`).

use crate::common::{prelude::*, *};
use folo_core::{is_grad_enabled, with_no_grad};

fn adapt_cfg(steps: usize, batch: usize, lr: f32) -> VenueAdaptConfig {
    VenueAdaptConfig::default().with_steps(steps).with_batch_size(batch).with_lr(lr)
}

fn adapt_nms() -> NmsConfig {
    NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() }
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

fn make_shifted_warm_dark(src: &Image) -> Image {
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

fn assert_adapt_and_restore<M: OmniModel>(
    model: &mut M,
    frames: &[Image],
    cfg: &VenueAdaptConfig,
    dets_check: Option<(&NmsConfig, &[Detection])>,
    label: &str,
) -> VenueAdaptReport {
    let snap = NormAffineSnapshot::capture(model, cfg.adapt_dynamics).unwrap();
    let before = snapshot_param_bits(model.omni_model());
    let rep = adapt_group_norm_affine(model, frames, cfg).unwrap();
    assert!(
        rep.params_adapted == snap.len()
            && rep.final_entropy < rep.initial_entropy
            && rep.mean_param_shift_l2 > 0.0
    );
    let after = snapshot_param_bits(model.omni_model());
    assert!(
        assert_only_matching_params_changed(
            &before,
            &after,
            |n| is_target_gn_param(n, cfg.adapt_dynamics),
            label
        ) > 0
    );
    snap.restore(model).unwrap();
    assert_eq!(snapshot_param_bits(model.omni_model()), before);
    if let Some((nms, dets_before)) = dets_check {
        assert_detections_bits_eq(&model.detect_image(&frames[0], nms, 0.0).unwrap(), dets_before, label);
    }
    rep
}

#[test]
fn photometric_calibrator_matches_shifted_venue_and_clamps_gain() {
    let source_frames = test_frames(32, 32, 6);
    let source_prof = VenueColorProfile::from_frames(&source_frames).unwrap();
    let id_cal = VenueColorCalibrator::fit(source_prof, &source_frames, 1.0, 2.5).unwrap();
    assert_eq!(
        (id_cal.gain(), id_cal.bias(), id_cal.apply_all(&source_frames).unwrap()),
        ([1.0; 3], [0.0; 3], source_frames.clone())
    );
    let shifted: Vec<Image> = source_frames.iter().map(make_shifted_warm_dark).collect();
    let cal = VenueColorCalibrator::fit(source_prof, &shifted, 1.0, 4.0).unwrap();
    let post = VenueColorProfile::from_frames(&cal.apply_all(&shifted).unwrap()).unwrap();
    assert!((0..3).all(|c| (post.mean[c] - source_prof.mean[c]).abs() < 0.02
        && (post.std[c] - source_prof.std[c]).abs() < 0.02));
    assert!(
        VenueColorCalibrator::fit(source_prof, &shifted, 1.0, 1.25)
            .unwrap()
            .gain()
            .iter()
            .all(|g| (0.8 - 1e-6..=1.25 + 1e-6).contains(g))
    );
    let mut flat = make_test_image(32, 32, 3);
    flat.data.as_chunks_mut::<3>().0.iter_mut().for_each(|px| px[1] = 32);
    let fcal = VenueColorCalibrator::fit(source_prof, std::slice::from_ref(&flat), 1.0, 3.0).unwrap();
    assert!(
        fcal.gain()[1] == 1.0
            && fcal.gain().iter().all(|v| v.is_finite())
            && VenueColorProfile::from_frames(&[]).is_err()
            && VenueColorCalibrator::fit(source_prof, &source_frames, 0.0, 2.0).is_err()
    );
}

#[test]
fn adapt_group_norm_pixel_latent_dynamics_rollback_no_grad_and_gpu() {
    let nms = adapt_nms();
    let frames: Vec<Image> = test_frames(32, 32, 6).iter().map(make_shifted_warm_dark).collect();

    // 1. Pixel + broadcast-view guard + Latent (VAE frozen) + dynamics + O2O + inside no_grad + batch invariance.
    let mut model = make_tiny_model(disc_act(4), 2, 0, false, 801);
    let dets_before = model.detect_image(&frames[0], &nms, 0.0).unwrap();
    assert_adapt_and_restore(
        &mut model,
        &frames,
        &adapt_cfg(4, 3, 5e-3),
        Some((&nms, &dets_before)),
        "pixel",
    );

    let mut latent = make_tiny_latent_model(909);
    let lframes = test_frames(128, 128, 2);
    let vae_before = snapshot_param_bits(latent.vae());
    assert_adapt_and_restore(&mut latent, &lframes, &adapt_cfg(2, 2, 5e-3), None, "latent");
    assert_eq!(snapshot_param_bits(latent.vae()), vae_before);

    let mut mdyn = make_tiny_model(disc_act(4), 2, 8, false, 811);
    boost_cls_bias(&mdyn, -0.6);
    assert_adapt_and_restore(
        &mut mdyn,
        &frames[..4],
        &adapt_cfg(3, 2, 5e-3).with_min_conf_margin(0.05).with_adapt_dynamics(true),
        None,
        "dyn",
    );

    let rep_ng = with_no_grad(|| {
        let r = adapt_group_norm_affine(&mut model, &frames[..4], &adapt_cfg(2, 2, 5e-3)).unwrap();
        assert!(!is_grad_enabled());
        r
    });
    assert!(is_grad_enabled() && rep_ng.final_entropy < rep_ng.initial_entropy);

    // 2. Transactional rollback on invalid input and poisoned NaN bias.
    let mut rb = make_tiny_model(disc_act(4), 2, 0, false, 821);
    rb.train();
    let cls_b = find_param(&rb, "detect_head.cls.p3.out.bias");
    copy_no_grad(&cls_b, &Tensor::full(cls_b.dims(), f32::NAN));
    let before_nan = snapshot_param_bits(&rb);
    assert!(
        adapt_group_norm_affine(&mut rb, &[], &VenueAdaptConfig::default()).is_err()
            && adapt_group_norm_affine(&mut rb, &frames[..2], &VenueAdaptConfig::default()).is_err()
            && rb.is_training()
            && snapshot_param_bits(&rb) == before_nan
    );

    // 3. GPU F32 + F16 parity and plan invalidation.
    let _plan_lock = gpu_plan_lock();
    let Some(dev) = gpu() else { return };
    let mut cpu_m = make_tiny_model(disc_act(4), 2, 0, false, 831);
    let mut gpu_m = clone_eval_on(&cpu_m, dev, DType::F32);
    let g_dets_before = gpu_m.detect_image(&frames[0], &nms, 0.0).unwrap();
    let cpu_rep = adapt_group_norm_affine(&mut cpu_m, &frames[..4], &adapt_cfg(3, 2, 5e-3)).unwrap();
    let gpu_rep = assert_adapt_and_restore(
        &mut gpu_m,
        &frames[..4],
        &adapt_cfg(3, 2, 5e-3),
        Some((&nms, &g_dets_before)),
        "gpu",
    );
    assert!(
        (gpu_rep.initial_entropy - cpu_rep.initial_entropy).abs() < 1e-3
            && (gpu_rep.final_entropy - cpu_rep.final_entropy).abs() < 1e-3
    );
    if gpu_supports_f16(dev) {
        let mut f16_m = clone_eval_on(&cpu_m, dev, DType::F16);
        assert_adapt_and_restore(&mut f16_m, &frames[..4], &adapt_cfg(4, 2, 5e-3), None, "f16");
    }
}
