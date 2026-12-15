//! Integration, separation, transform, determinism, thread-independence, and serde tests for the
//! zero-shot unseen-venue generalization benchmark (`folo_bench::omni::generalization`).

use folo_bench::omni::generalization::apply_lighting_shift;
use folo_bench::omni::{
    CameraShift, LightingShift, OMNI_BENCH_ENGINE_VERSION, OMNI_GENERALIZATION_ENGINE_VERSION,
    OmniBenchError, OmniEntry, OmniGeneralizationConfig, OmniGeneralizationReport, OmniStepOut,
    ProceduralCopyLastEntry, ProceduralOracleOmniEntry, apply_camera_shift, evaluate_omni_generalization,
};
use folo_bench::world::{MAX_PSNR_DB, WorldRolloutContext};
use folo_data::Image;
use folo_data::world::{Action, Environment, FrameBox, ProceduralEnv};
use folo_vision::Detection;

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Wrapper altering reported wall-clock timings to prove fingerprints ignore timing jitter.
struct SlowWrapper<E> {
    inner: E,
    detect_ms: f64,
    step_ms: f64,
}

impl<E: OmniEntry> OmniEntry for SlowWrapper<E> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
        let (dets, _) = self.inner.detect_static(frame)?;
        Ok((dets, self.detect_ms))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
        self.inner.reset(ctx)
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> folo_bench::omni::Result<Vec<Detection>> {
        self.inner.step_observe(observed_frame, prev_action)
    }

    fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
        let mut out = self.inner.step_rollout(action)?;
        out.step_ms = self.step_ms;
        Ok(out)
    }
}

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
    let mut oracle = ProceduralOracleOmniEntry::from_config(&cfg);
    let rep_o = evaluate_omni_generalization(&cfg, &mut oracle).unwrap();
    assert_eq!(rep_o.engine_version, OMNI_GENERALIZATION_ENGINE_VERSION);
    assert_eq!(rep_o.entry_name, "procedural-oracle-omni");
    assert_eq!(rep_o.fingerprint.len(), 32);
    assert_eq!(rep_o.unseen_venues.len(), cfg.unseen_venues.len());

    assert!(rep_o.in_domain.clean_map50 >= 0.99);
    assert!(rep_o.unseen_mean.clean_map50 >= 0.99);
    assert_eq!(rep_o.generalization_gap_map50, 0.0);
    assert_eq!(rep_o.generalization_gap_psnr, Some(0.0));
    assert_eq!(rep_o.unseen_mean.psnr_1, Some(MAX_PSNR_DB));
    assert_eq!(rep_o.unseen_mean.ssim_1, 1.0);
    assert_eq!(rep_o.unseen_mean.forecast_h1_map50, 1.0);
    assert_eq!(rep_o.unseen_mean.entity_iou_f1, 1.0);
    assert_eq!(rep_o.unseen_mean.entity_centroid_err, Some(0.0));
    for vm in &rep_o.unseen_venues {
        assert!(vm.clean_map50 >= 0.99, "{} clean_map50={}", vm.venue_name, vm.clean_map50);
        assert!(vm.clean_map50_95 >= 0.99, "{} clean_map50_95={}", vm.venue_name, vm.clean_map50_95);
        assert_eq!(vm.forecast_h1_map50, 1.0);
        assert_eq!(vm.psnr_1, Some(MAX_PSNR_DB));
        assert_eq!(vm.ssim_1, 1.0);
        assert_eq!(vm.entity_iou_f1, 1.0);
        assert_eq!(vm.entity_centroid_err, Some(0.0));
    }

    // 2. ProceduralCopyLastEntry: 0.0 detection & strictly lower PSNR.
    let mut copy = ProceduralCopyLastEntry::new();
    let rep_c = evaluate_omni_generalization(&cfg, &mut copy).unwrap();
    assert_eq!(rep_c.in_domain.clean_map50, 0.0);
    assert_eq!(rep_c.unseen_mean.clean_map50, 0.0);
    assert_eq!(rep_c.unseen_mean.clean_map50_95, 0.0);
    assert_eq!(rep_c.unseen_mean.forecast_h1_map50, 0.0);
    assert_eq!(rep_c.unseen_mean.entity_iou_f1, 0.0);
    assert_eq!(rep_c.unseen_mean.entity_centroid_err, None);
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
    let run_oracle = || {
        let mut e = ProceduralOracleOmniEntry::from_config(&cfg);
        evaluate_omni_generalization(&cfg, &mut e).unwrap()
    };
    let run_copy = || {
        let mut e = ProceduralCopyLastEntry::new();
        evaluate_omni_generalization(&cfg, &mut e).unwrap()
    };

    let (o1a, o1b, o4) = (in_pool(1, &run_oracle), in_pool(1, &run_oracle), in_pool(4, &run_oracle));
    assert_eq!(o1a, o1b);
    assert_eq!(o1a, o4);
    assert_eq!(o1a.fingerprint, o4.fingerprint);

    let (c1, c4) = (in_pool(1, &run_copy), in_pool(4, &run_copy));
    assert_eq!(c1, c4);
    assert_eq!(c1.fingerprint, c4.fingerprint);

    // Wall-clock latencies must not perturb the fingerprint.
    let mut slow =
        SlowWrapper { inner: ProceduralOracleOmniEntry::from_config(&cfg), detect_ms: 14.5, step_ms: 33.2 };
    let rep_slow = evaluate_omni_generalization(&cfg, &mut slow).unwrap();
    assert_eq!(rep_slow.fingerprint, o1a.fingerprint);

    // JSON round-trip of config and report.
    let cfg_back: OmniGeneralizationConfig =
        serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(cfg_back, cfg);
    let rep_back: OmniGeneralizationReport =
        serde_json::from_str(&serde_json::to_string(&o1a).unwrap()).unwrap();
    assert_eq!(rep_back, o1a);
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
    let warm2 = apply_lighting_shift(&frame, LightingShift::new(1.25, 0.6)).unwrap();
    assert_eq!(warm, warm2);
    assert_ne!(warm.data, frame.data);

    // ZoomCrop & Aspect16x9 deterministically transform frames and remap centered boxes cleanly.
    let center_box = vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }];
    let (z_img, z_boxes) =
        apply_camera_shift(&frame, &center_box, CameraShift::ZoomCrop { zoom: 1.25 }).unwrap();
    assert_eq!((z_img.width, z_img.height), (frame.width, frame.height));
    assert_ne!(z_img.data, frame.data);
    assert_eq!(z_boxes.len(), 1);
    assert!(z_boxes[0].w > center_box[0].w && z_boxes[0].h > center_box[0].h);

    let (a_img, a_boxes) = apply_camera_shift(&frame, &center_box, CameraShift::Aspect16x9).unwrap();
    assert_eq!((a_img.width, a_img.height), (frame.width, frame.height));
    assert_ne!(a_img.data, frame.data);
    assert_eq!(a_boxes.len(), 1);
    assert!((a_boxes[0].w - center_box[0].w).abs() < 1e-4 && a_boxes[0].h > center_box[0].h);

    // Edge box cropped out by Aspect16x9 is dropped cleanly.
    let top_edge_box = vec![FrameBox { class_id: 1, cx: 0.5, cy: 0.04, w: 0.05, h: 0.05 }];
    let (_, dropped) = apply_camera_shift(&frame, &top_edge_box, CameraShift::Aspect16x9).unwrap();
    assert!(dropped.is_empty());

    // Invalid configs and transform parameters rejected cleanly.
    let bad_lighting = [
        LightingShift::new(0.0, 0.0),
        LightingShift::new(-1.0, 0.0),
        LightingShift::new(1.0, 1.5),
        LightingShift::new(f32::NAN, 0.0),
    ];
    for bl in bad_lighting {
        assert!(matches!(apply_lighting_shift(&frame, bl), Err(OmniBenchError::Config(_))));
    }
    for bc in [
        CameraShift::ZoomCrop { zoom: 1.0 },
        CameraShift::ZoomCrop { zoom: 0.8 },
        CameraShift::ZoomCrop { zoom: 3.0 },
        CameraShift::ZoomCrop { zoom: f32::NAN },
    ] {
        assert!(matches!(apply_camera_shift(&frame, &boxes, bc), Err(OmniBenchError::Config(_))));
    }

    let mut no_unseen = cfg.clone();
    no_unseen.unseen_venues.clear();
    let mut dup_name = cfg.clone();
    dup_name.unseen_venues[0].venue_name = cfg.in_domain.venue_name.clone();
    let mut zero_ep = cfg.clone();
    zero_ep.episodes_per_venue = 0;

    let mut copy = ProceduralCopyLastEntry::new();
    for bad in [no_unseen, dup_name, zero_ep] {
        assert!(matches!(evaluate_omni_generalization(&bad, &mut copy), Err(OmniBenchError::Config(_))));
    }
}

#[test]
fn fingerprint_tracks_full_venue_spec_and_entity_f1_ignores_low_conf_tails() {
    let cfg_a = OmniGeneralizationConfig::default_rooms();
    let mut cfg_b = cfg_a.clone();
    cfg_b.in_domain.env_spec.rules.step_reward += 0.25;
    let mut cfg_c = cfg_a.clone();
    cfg_c.in_domain.env_spec.player.color = [11, 22, 33];

    let rep_a =
        evaluate_omni_generalization(&cfg_a, &mut ProceduralOracleOmniEntry::from_config(&cfg_a)).unwrap();
    let rep_b =
        evaluate_omni_generalization(&cfg_b, &mut ProceduralOracleOmniEntry::from_config(&cfg_b)).unwrap();
    let rep_c =
        evaluate_omni_generalization(&cfg_c, &mut ProceduralOracleOmniEntry::from_config(&cfg_c)).unwrap();
    assert_ne!(rep_a.fingerprint, rep_b.fingerprint, "rules.step_reward must alter fingerprint");
    assert_ne!(rep_a.fingerprint, rep_c.fingerprint, "player.color must alter fingerprint");

    // Low-confidence tail detections (< 0.25) emitted for mAP PR curves must not collapse entity_iou_f1.
    struct TailNoiseOracle(ProceduralOracleOmniEntry);
    impl OmniEntry for TailNoiseOracle {
        fn name(&self) -> &str {
            "tail-noise-oracle"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.0.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.0.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.0.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            let mut out = self.0.step_rollout(action)?;
            for k in 0..20 {
                let x = (k % 5) as f32 * 8.0;
                out.anticipated_detections.push(Detection {
                    bbox: folo_vision::Xyxy::new(x, 0.0, x + 4.0, 4.0),
                    score: 0.05,
                    class: 0,
                });
            }
            Ok(out)
        }
    }
    let mut noisy = TailNoiseOracle(ProceduralOracleOmniEntry::from_config(&cfg_a));
    let rep_noisy = evaluate_omni_generalization(&cfg_a, &mut noisy).unwrap();
    assert_eq!(rep_noisy.in_domain.entity_iou_f1, 1.0);
    assert_eq!(rep_noisy.unseen_mean.entity_iou_f1, 1.0);
}
