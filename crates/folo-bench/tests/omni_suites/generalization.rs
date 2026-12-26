//! Integration, separation, transform, determinism, thread-independence, and serde tests for the
//! zero-shot unseen-venue generalization benchmark (`folo_bench::omni::generalization`).

use super::common::{
    WrapOmni, assert_close_f64, assert_json_roundtrip, assert_omni_config_err, assert_thread_deterministic,
};
use folo_bench::omni::generalization::apply_lighting_shift;
use folo_bench::omni::{
    CameraShift, LightingShift, OMNI_BENCH_ENGINE_VERSION, OMNI_GENERALIZATION_ENGINE_VERSION,
    OmniGeneralizationConfig, ProceduralCopyLastEntry, ProceduralOracleOmniEntry, apply_camera_shift,
    evaluate_omni_generalization,
};
use folo_bench::world::MAX_PSNR_DB;
use folo_data::world::{Environment, FrameBox, ProceduralEnv};
use folo_vision::{Detection, Xyxy};

#[test]
fn oracle_and_copy_last_separation_on_default_rooms() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1);
    let cfg = OmniGeneralizationConfig::default_rooms();
    assert!(cfg.unseen_venues.len() >= 3);
    cfg.validate().unwrap();

    // Every unseen venue must differ from the base room in backdrop style, walls, and palette.
    for v in &cfg.unseen_venues {
        assert_ne!(v.venue_name, cfg.in_domain.venue_name);
        assert_ne!(v.env_spec.theme.style, cfg.in_domain.env_spec.theme.style);
        assert_ne!(v.env_spec.theme.background, cfg.in_domain.env_spec.theme.background);
        assert_ne!(v.env_spec.walls, cfg.in_domain.env_spec.walls);
    }

    // 1. ProceduralOracleOmniEntry: upper bound across in-domain and all unseen venues.
    let rep_o =
        evaluate_omni_generalization(&cfg, &mut ProceduralOracleOmniEntry::from_config(&cfg)).unwrap();
    assert_eq!(
        (rep_o.engine_version, rep_o.entry_name.as_str(), rep_o.fingerprint.len(), rep_o.unseen_venues.len()),
        (OMNI_GENERALIZATION_ENGINE_VERSION, "procedural-oracle-omni", 32, cfg.unseen_venues.len())
    );
    assert!(rep_o.in_domain.clean_map50 >= 0.99 && rep_o.unseen_mean.clean_map50 >= 0.99);
    assert_eq!(
        (
            rep_o.generalization_gap_map50,
            rep_o.generalization_gap_psnr,
            rep_o.unseen_mean.psnr_1,
            rep_o.unseen_mean.ssim_1,
            rep_o.unseen_mean.forecast_h1_map50,
            rep_o.unseen_mean.entity_iou_f1,
            rep_o.unseen_mean.entity_centroid_err,
        ),
        (0.0, Some(0.0), Some(MAX_PSNR_DB), 1.0, 1.0, 1.0, Some(0.0))
    );
    for vm in &rep_o.unseen_venues {
        assert!(vm.clean_map50 >= 0.99, "{} clean_map50={}", vm.venue_name, vm.clean_map50);
        assert!(vm.clean_map50_95 >= 0.99, "{} clean_map50_95={}", vm.venue_name, vm.clean_map50_95);
        assert_eq!(
            (vm.forecast_h1_map50, vm.psnr_1, vm.ssim_1, vm.entity_iou_f1, vm.entity_centroid_err),
            (1.0, Some(MAX_PSNR_DB), 1.0, 1.0, Some(0.0))
        );
    }

    // 2. ProceduralCopyLastEntry: 0.0 detection & strictly lower PSNR.
    let rep_c = evaluate_omni_generalization(&cfg, &mut ProceduralCopyLastEntry::new()).unwrap();
    assert_eq!(
        (
            rep_c.in_domain.clean_map50,
            rep_c.unseen_mean.clean_map50,
            rep_c.unseen_mean.clean_map50_95,
            rep_c.unseen_mean.forecast_h1_map50,
            rep_c.unseen_mean.entity_iou_f1,
            rep_c.unseen_mean.entity_centroid_err,
        ),
        (0.0, 0.0, 0.0, 0.0, 0.0, None)
    );
    let copy_psnr = rep_c.unseen_mean.psnr_1.unwrap();
    assert!(
        copy_psnr < MAX_PSNR_DB - 5.0,
        "copy-last PSNR ({copy_psnr}) must be strictly lower than oracle ({MAX_PSNR_DB})"
    );
    assert!(rep_c.unseen_mean.ssim_1 < 1.0);
    assert_ne!(rep_o.fingerprint, rep_c.fingerprint);
}

#[test]
fn fingerprint_determinism_rayon_thread_independence_and_serde_roundtrip() {
    let cfg = OmniGeneralizationConfig::default_rooms();
    let o1a = assert_thread_deterministic(&[1, 4], &|| {
        evaluate_omni_generalization(&cfg, &mut ProceduralOracleOmniEntry::from_config(&cfg)).unwrap()
    });
    assert_thread_deterministic(&[4], &|| {
        evaluate_omni_generalization(&cfg, &mut ProceduralCopyLastEntry::new()).unwrap()
    });

    // Wall-clock latencies must not perturb the fingerprint.
    let mut slow = WrapOmni::new(ProceduralOracleOmniEntry::from_config(&cfg))
        .without_fork()
        .with_detect_ms(14.5)
        .with_step_ms(33.2);
    assert_eq!(evaluate_omni_generalization(&cfg, &mut slow).unwrap().fingerprint, o1a.fingerprint);

    // JSON round-trip of config and report.
    assert_json_roundtrip(&cfg);
    assert_json_roundtrip(&o1a);
}

#[test]
fn lighting_camera_transforms_and_config_validation() {
    let cfg = OmniGeneralizationConfig::default_rooms();
    let mut env = ProceduralEnv::new(cfg.in_domain.env_spec.clone()).unwrap();
    let frame = env.reset(7).frame;
    let boxes = env.render_boxes();
    assert!(!boxes.is_empty());

    // Identity lighting & camera are bit-identical.
    assert_eq!(apply_lighting_shift(&frame, LightingShift::identity()).unwrap(), frame);
    assert_eq!(
        apply_camera_shift(&frame, &boxes, CameraShift::None).unwrap(),
        (frame.clone(), boxes.clone())
    );

    // Non-identity lighting deterministically alters pixels while preserving dimensions.
    let warm = apply_lighting_shift(&frame, LightingShift::new(1.25, 0.6)).unwrap();
    assert_eq!(warm, apply_lighting_shift(&frame, LightingShift::new(1.25, 0.6)).unwrap());
    assert_ne!(warm.data, frame.data);

    // ZoomCrop & Aspect16x9 deterministically transform frames and remap centered boxes cleanly.
    let center_box = vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }];
    let (z_img, z_boxes) =
        apply_camera_shift(&frame, &center_box, CameraShift::ZoomCrop { zoom: 1.25 }).unwrap();
    assert_eq!((z_img.width, z_img.height, z_boxes.len()), (frame.width, frame.height, 1));
    assert_ne!(z_img.data, frame.data);
    assert!(z_boxes[0].w > center_box[0].w && z_boxes[0].h > center_box[0].h);

    let (a_img, a_boxes) = apply_camera_shift(&frame, &center_box, CameraShift::Aspect16x9).unwrap();
    assert_eq!((a_img.width, a_img.height, a_boxes.len()), (frame.width, frame.height, 1));
    assert_ne!(a_img.data, frame.data);
    assert_close_f64(a_boxes[0].w as f64, center_box[0].w as f64, 1e-4, "aspect box width");
    assert!(a_boxes[0].h > center_box[0].h);

    // Edge box cropped out by Aspect16x9 is dropped cleanly.
    let top_edge_box = vec![FrameBox { class_id: 1, cx: 0.5, cy: 0.04, w: 0.05, h: 0.05 }];
    assert!(apply_camera_shift(&frame, &top_edge_box, CameraShift::Aspect16x9).unwrap().1.is_empty());

    // Invalid configs and transform parameters rejected cleanly.
    for bl in [
        LightingShift::new(0.0, 0.0),
        LightingShift::new(-1.0, 0.0),
        LightingShift::new(1.0, 1.5),
        LightingShift::new(f32::NAN, 0.0),
    ] {
        assert_omni_config_err(apply_lighting_shift(&frame, bl), "bad lighting");
    }
    for bc in [
        CameraShift::ZoomCrop { zoom: 1.0 },
        CameraShift::ZoomCrop { zoom: 0.8 },
        CameraShift::ZoomCrop { zoom: 3.0 },
        CameraShift::ZoomCrop { zoom: f32::NAN },
    ] {
        assert_omni_config_err(apply_camera_shift(&frame, &boxes, bc), "bad camera");
    }

    let mut no_unseen = cfg.clone();
    no_unseen.unseen_venues.clear();
    let mut dup_name = cfg.clone();
    dup_name.unseen_venues[0].venue_name = cfg.in_domain.venue_name.clone();
    let mut zero_ep = cfg.clone();
    zero_ep.episodes_per_venue = 0;

    let mut copy = ProceduralCopyLastEntry::new();
    for bad in [no_unseen, dup_name, zero_ep] {
        assert_omni_config_err(evaluate_omni_generalization(&bad, &mut copy), "bad gen cfg");
    }
}

#[test]
fn fingerprint_tracks_full_venue_spec_and_entity_f1_ignores_low_conf_tails() {
    let cfg_a = OmniGeneralizationConfig::default_rooms();
    let mut cfg_b = cfg_a.clone();
    cfg_b.in_domain.env_spec.rules.step_reward += 0.25;
    let mut cfg_c = cfg_a.clone();
    cfg_c.in_domain.env_spec.player.color = [11, 22, 33];

    let fp = |c: &OmniGeneralizationConfig| {
        evaluate_omni_generalization(c, &mut ProceduralOracleOmniEntry::from_config(c)).unwrap().fingerprint
    };
    let (fp_a, fp_b, fp_c) = (fp(&cfg_a), fp(&cfg_b), fp(&cfg_c));
    assert_ne!(fp_a, fp_b, "rules.step_reward must alter fingerprint");
    assert_ne!(fp_a, fp_c, "player.color must alter fingerprint");

    // Low-confidence tail detections (< 0.25) emitted for mAP PR curves must not collapse entity_iou_f1.
    let mut noisy = WrapOmni::new(ProceduralOracleOmniEntry::from_config(&cfg_a))
        .with_name("tail-noise-oracle")
        .without_fork()
        .on_rollout(|inner, action| {
            let mut out = inner.step_rollout(action)?;
            for k in 0..20 {
                let x = (k % 5) as f32 * 8.0;
                out.anticipated_detections.push(Detection {
                    bbox: Xyxy::new(x, 0.0, x + 4.0, 4.0),
                    score: 0.05,
                    class: 0,
                });
            }
            Ok(out)
        });
    let rep_noisy = evaluate_omni_generalization(&cfg_a, &mut noisy).unwrap();
    assert_eq!((rep_noisy.in_domain.entity_iou_f1, rep_noisy.unseen_mean.entity_iou_f1), (1.0, 1.0));
}
