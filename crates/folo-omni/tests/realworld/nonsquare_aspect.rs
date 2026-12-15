//! End-to-end non-square aspect ratio (landscape 3:2 `[96, 64]`, 2:1 `[128, 64]`, `[256, 128]`,
//! and portrait 2:3 `[64, 96]`, `[128, 256]`) integration tests for `folo-omni`.
//!
//! Guards against `[width, height]` vs `[height, width]` transpositions across `FoloOmniModel`,
//! `LatentOmniModel`, `OmniDetectHead` anchor grids & box decoding, `OmniRolloutEngine`,
//! `BatchedOmniRolloutEngine`, `TemporalDetectEngine`, `OmniReflexRunner`, `OmniObjective`,
//! `OmniTrainer`, `.folo` save/load round-trips, and GPU `ForwardPlans` replay.

use crate::common;

use std::sync::Arc;

use common::{
    assert_bits_eq, assert_close, clone_eval_on, disc_space, gpu, gpu_plan_lock, make_future_pyramid,
    make_test_image, perturb_zero_inits, sample_euler, small_sota_ac_cfg, sq_mean_sum, to_cpu_f32,
};
use folo_api::{OmniAxis, OmniPlanObjective, OmniTrainMode};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    Action, FrameBox, WorldDataset, WorldSynthConfig, env_entity_classes, open_world, write_world_synth,
};
use folo_nn::{Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};
use folo_test_support::TestDir;
use folo_vision::boxes::Xyxy;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, SpatialCodec, WorldActionConfig, WorldVae, WorldVaeConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FoloOmniModel, LatentOmniModel, ObjectAwareBranchScorer,
    OmniActorCritic, OmniActorCriticConfig, OmniBestMetric, OmniModelConfig, OmniObjective,
    OmniObjectiveConfig, OmniPerceptionContext, OmniReflexRunner, OmniRlFeatureMode, OmniRolloutEngine,
    OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta, TemporalDetectEngine, build_object_weight_map,
    corrupt_target_frames_with_boxes_in_space, extract_rl_features_from_ctx_mode, load_omni_weights,
    save_omni_weights,
};

fn nonsquare_model_cfg(w: usize, h: usize, nc: usize, ctx_len: usize, num_actions: usize) -> OmniModelConfig {
    let names = (0..nc).map(|i| format!("cls{i}")).collect();
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [w, h],
        nc,
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
    .with_class_names(names)
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_iou_head(true)
    .with_o2o_head(true)
    .with_object_prior(true)
    .with_predictive_fusion(true)
}

fn build_perturbed_model(cfg: OmniModelConfig, seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let model = FoloOmniModel::new(cfg, &mut rng).expect("construct FoloOmniModel");
    perturb_zero_inits(&model, &mut rng);
    model
}

fn expected_anchor_count(w: usize, h: usize, strides: [u32; 3]) -> usize {
    strides.iter().map(|&s| (h / s as usize) * (w / s as usize)).sum()
}

fn check_head_anchor_levels(
    head: &folo_vision::model::v2::HeadOutputV2,
    w_px: usize,
    h_px: usize,
    strides: [u32; 3],
) {
    assert_eq!(head.anchors.levels.len(), 3);
    for (lvl, &s) in head.anchors.levels.iter().zip(&strides) {
        assert_eq!(lvl.height, h_px / s as usize, "level stride {s} height mismatch");
        assert_eq!(lvl.width, w_px / s as usize, "level stride {s} width mismatch");
        assert_eq!(lvl.stride, s);
    }
    let total = expected_anchor_count(w_px, h_px, strides);
    assert_eq!(head.anchors.len(), total);
    assert_eq!(head.box_raw.dims()[2], total);
    assert_eq!(head.cls_raw.dims()[2], total);
}

#[test]
fn nonsquare_model_forward_backward_and_folo_roundtrip() {
    let dir = TestDir::new("omni-nonsquare-io");

    for (idx, [w, h]) in [[96usize, 64usize], [128, 64], [64, 96]].into_iter().enumerate() {
        let mut rng = Rng::seed(1601 + idx as u64 * 37);
        let cfg = nonsquare_model_cfg(w, h, 3, 2, 5);
        assert_eq!(cfg.image_size, [w, h]);
        assert_eq!(cfg.operating_size(), [w, h]);
        let model = build_perturbed_model(cfg.clone(), 1610 + idx as u64);
        let spec = OmniScale::TinyTest.spec();

        let x = Tensor::randn([2, 3, h, w], 0.0, 0.5, &mut rng).requires_grad_();
        let ctx = Tensor::randn([2, 6, h, w], 0.0, 0.5, &mut rng);
        let t = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
        let tau = Tensor::from_slice(&[0.05f32, 0.10], [2]).unwrap();
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let mem = Tensor::randn([2, 8, h / 8, w / 8], 0.0, 0.3, &mut rng);

        // 1. Perception encoder, neck, detect head, and predictive fusion shapes.
        let pyr = model.encoder.forward(&x).unwrap();
        assert_eq!(pyr.s0.dims(), &[2, spec.encoder[0], h, w]);
        assert_eq!(pyr.s1.dims(), &[2, spec.encoder[1], h / 2, w / 2]);
        assert_eq!(pyr.s2.dims(), &[2, spec.encoder[2], h / 4, w / 4]);
        assert_eq!(pyr.p3.dims(), &[2, spec.encoder[3], h / 8, w / 8]);
        assert_eq!(pyr.p4.dims(), &[2, spec.encoder[4], h / 16, w / 16]);
        assert_eq!(pyr.p5.dims(), &[2, spec.encoder[5], h / 32, w / 32]);

        let (head, neck, cls_maps) = model.forward_vision(&x).unwrap();
        assert_eq!(neck.n3.dims(), &[2, spec.neck[0], h / 8, w / 8]);
        assert_eq!(neck.n4.dims(), &[2, spec.neck[1], h / 16, w / 16]);
        assert_eq!(neck.n5.dims(), &[2, spec.neck[2], h / 32, w / 32]);
        assert_eq!(cls_maps[0].dims(), &[2, 3, h / 8, w / 8]);
        assert_eq!(cls_maps[1].dims(), &[2, 3, h / 16, w / 16]);
        assert_eq!(cls_maps[2].dims(), &[2, 3, h / 32, w / 32]);
        check_head_anchor_levels(&head, w, h, [8, 16, 32]);

        let prior = make_future_pyramid(2, h, w, 0.4, &mut rng);
        let (head_fused, neck_fused, _) = model.forward_vision_with_prior(&x, &prior).unwrap();
        assert_eq!(neck_fused.n3.dims(), &[2, spec.neck[0], h / 8, w / 8]);
        check_head_anchor_levels(&head_fused, w, h, [8, 16, 32]);

        // 2. Dynamics core + SpatialMemoryCell + ObjectPriorInjector + FuturePyramidAdapter.
        let pctx = model.extract_perception_context(&ctx).unwrap();
        assert_eq!(pctx.n3.dims(), &[2, spec.neck[0], h / 8, w / 8]);
        assert_eq!(pctx.delta_n3.dims(), &[2, spec.neck[0], h / 8, w / 8]);

        let dyn_out =
            model.predict_velocity_omni(&x, &ctx, &t, &tau, &act, Some(&mem), Some(&pctx), true).unwrap();
        assert_eq!(dyn_out.velocity.dims(), &[2, 3, h, w]);
        assert_eq!(dyn_out.memory_out.as_ref().unwrap().dims(), &[2, 8, h / 8, w / 8]);
        assert_eq!(dyn_out.reward.as_ref().unwrap().dims(), &[2, 1]);
        assert_eq!(dyn_out.done_logits.as_ref().unwrap().dims(), &[2, 2]);
        let fp = dyn_out.future_pyramid.as_ref().unwrap();
        assert_eq!(fp.f3.dims(), &[2, spec.neck[0], h / 8, w / 8]);
        assert_eq!(fp.f4.dims(), &[2, spec.neck[1], h / 16, w / 16]);
        assert_eq!(fp.f5.dims(), &[2, spec.neck[2], h / 32, w / 32]);

        // 3. Backward pass across all active sub-modules.
        let loss = sq_mean_sum(&[
            &head_fused.box_raw,
            &head_fused.cls_raw,
            head_fused.iou_raw.as_ref().unwrap(),
            &dyn_out.velocity,
            dyn_out.memory_out.as_ref().unwrap(),
            dyn_out.reward.as_ref().unwrap(),
            dyn_out.done_logits.as_ref().unwrap(),
            &fp.f3,
            &fp.f4,
            &fp.f5,
        ]);
        let grads = loss.backward().unwrap();
        let dx = grads.get(&x).expect("input x gradient");
        assert_eq!(dx.dims(), &[2, 3, h, w]);
        assert!(to_cpu_f32(dx).iter().all(|v| v.is_finite()));
        for prefix in [
            "encoder.",
            "neck.",
            "detect_head.",
            "predictive_gate.",
            "object_prior.",
            "dynamics.",
            "future_adapter.",
        ] {
            let mut hit = 0usize;
            for (name, p) in model.named_parameters() {
                if name.starts_with(prefix)
                    && let Some(g) = grads.get(&p)
                {
                    let vals = to_cpu_f32(g);
                    assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad on {name} ({w}x{h})");
                    if vals.iter().any(|&v| v.abs() > 0.0) {
                        hit += 1;
                    }
                }
            }
            assert!(hit > 0, "expected non-zero gradients under prefix `{prefix}` for {w}x{h}");
        }

        // 4. `.folo` save/load round-trip preserves [w, h] and reproduces outputs bit-identically.
        model.eval();
        let path = dir.path().join(format!("omni_{w}x{h}.folo"));
        let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 2, Some(disc_space(5))).unwrap();
        save_omni_weights(&path, &model, &meta, None).unwrap();
        let (reloaded, reloaded_meta) = load_omni_weights(&path).unwrap();
        assert_eq!(reloaded_meta.model.image_size, [w, h]);
        assert_eq!(reloaded.config().image_size, [w, h]);

        let _ng = no_grad();
        let x_eval = x.detach();
        let (h0, _, _) = model.forward_vision(&x_eval).unwrap();
        let (h1, _, _) = reloaded.forward_vision(&x_eval).unwrap();
        assert_bits_eq(&h0.box_raw, &h1.box_raw, &format!("roundtrip box {w}x{h}"));
        assert_bits_eq(&h0.cls_raw, &h1.cls_raw, &format!("roundtrip cls {w}x{h}"));
        let d0 = model.predict_velocity_omni(&x_eval, &ctx, &t, &tau, &act, Some(&mem), None, true).unwrap();
        let d1 =
            reloaded.predict_velocity_omni(&x_eval, &ctx, &t, &tau, &act, Some(&mem), None, true).unwrap();
        assert_bits_eq(&d0.velocity, &d1.velocity, &format!("roundtrip vel {w}x{h}"));
    }
}

#[test]
fn nonsquare_engines_box_axes_and_reflex_runner() {
    for (idx, [w, h]) in [[96usize, 64usize], [64usize, 96usize]].into_iter().enumerate() {
        let cfg = nonsquare_model_cfg(w, h, 3, 2, 4).with_o2o_head(false);
        let model = build_perturbed_model(cfg.clone(), 2100 + idx as u64);
        model.eval();

        // 1. Explicit X-vs-Y anchor grid & asymmetric 4-side DFL box decoding check:
        //    Activate ONLY an interior-margin extreme P3 cell with 4 distinct DFL side distances
        //    (left=1, top=2, right=3, bottom=0 cells) so swapping any axis or side pair fails!
        {
            let _ng = no_grad();
            let x = Tensor::zeros([1, 3, h, w]);
            let (mut head, _, _) = model.forward_vision(&x).unwrap();
            let (p3_h, p3_w) = (h / 8, w / 8);
            let total_a = head.anchors.len();
            let mut cls_vals = vec![-12.0f32; 3 * total_a];
            let (target_x, target_y) = if w > h { (p3_w - 2, 2usize) } else { (2usize, p3_h - 2) };
            let target_idx = target_y * p3_w + target_x;
            cls_vals[target_idx] = 8.0; // class 0 strongly active at single anchor
            head.cls_raw = Tensor::from_vec(cls_vals, [1, 3, total_a]).unwrap();
            // Distinct sharp DFL peaks for [left=1, top=2, right=3, bottom=0] cells (stride 8).
            let rm = cfg.reg_max;
            let mut box_vals = vec![-30.0f32; 4 * rm * total_a];
            let side_bins = [1usize, 2, 3, 0];
            for (side, &bin) in side_bins.iter().enumerate() {
                let ch = side * rm + bin;
                box_vals[ch * total_a + target_idx] = 30.0;
            }
            head.box_raw = Tensor::from_vec(box_vals, [1, 4 * rm, total_a]).unwrap();
            head.iou_raw = None;
            let dets = head
                .detections(&NmsConfig { conf: 0.5, ..NmsConfig::default() }, 0.0)
                .unwrap()
                .pop()
                .unwrap();
            assert_eq!(dets.len(), 1, "expected 1 box at extreme anchor for {w}x{h}");
            let b = dets[0].bbox;
            let ax = (target_x as f32 + 0.5) * 8.0;
            let ay = (target_y as f32 + 0.5) * 8.0;
            let (want_x1, want_y1) = (ax - 8.0, ay - 16.0);
            let (want_x2, want_y2) = (ax + 24.0, ay);
            assert!((b.x1 - want_x1).abs() < 1e-2, "{w}x{h}: x1={}, want {want_x1}", b.x1);
            assert!((b.y1 - want_y1).abs() < 1e-2, "{w}x{h}: y1={}, want {want_y1}", b.y1);
            assert!((b.x2 - want_x2).abs() < 1e-2, "{w}x{h}: x2={}, want {want_x2}", b.x2);
            assert!((b.y2 - want_y2).abs() < 1e-2, "{w}x{h}: y2={}, want {want_y2}", b.y2);
            if w > h {
                assert!(b.x2 > h as f32, "landscape far-right x2 ({}) must exceed height ({h})", b.x2);
            } else {
                assert!(b.y2 > w as f32, "portrait far-bottom y2 ({}) must exceed width ({w})", b.y2);
            }
        }

        let frames: Vec<_> = (0..4u8).map(|p| make_test_image(w as u32, h as u32, p)).collect();
        let transposed_frame = make_test_image(h as u32, w as u32, 9);
        let nms = NmsConfig { conf: 0.25, ..NmsConfig::default() };

        // 2. OmniRolloutEngine: frame_image exact [w, h] + anticipated_detections.
        let mut rollout =
            OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_euler(1, true), 42).unwrap();
        rollout.reset_frames(&frames[..2], Some(42)).unwrap();
        let step = rollout.step(&Action::Discrete(1)).unwrap();
        assert_eq!(step.frame.dims(), &[1, 3, h, w]);
        let out_img = step.frame_image().unwrap();
        assert_eq!((out_img.width as usize, out_img.height as usize), (w, h));
        let _ant = step.anticipated_detections(rollout.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

        // 3. BatchedOmniRolloutEngine: FullEncode + FuturePyramidReuse + step_batch_latents + decode.
        let mut batched =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_euler(1, true), 3, 77)
                .unwrap();
        batched.reset_broadcast(&frames[..2], &[Action::Discrete(0)], Some(77)).unwrap();
        let actions = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)];
        let b_step = batched.step_batch(&actions).unwrap();
        assert_eq!(b_step.frames.as_ref().unwrap().dims(), &[3, 3, h, w]);
        assert_eq!(b_step.raw_latents.dims(), &[3, 3, h, w]);
        let b_dets = batched
            .decode_branch_detections(
                b_step.future_pyramid.as_ref().expect("future_pyramid"),
                &nms,
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap();
        assert_eq!(b_dets.len(), 3);
        batched.set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let b_lat = batched.step_batch_latents(&actions).unwrap();
        assert_eq!(b_lat.raw_latents.dims(), &[3, 3, h, w]);
        assert!(b_lat.frames.is_none());
        let b_lat_dets = batched
            .decode_branch_detections(
                b_lat.future_pyramid.as_ref().expect("future_pyramid"),
                &nms,
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap();
        assert_eq!(b_lat_dets.len(), 3);

        // 4. TemporalDetectEngine: reset, detect_next (used_prior), anticipate, transposed-frame rejection.
        let mut temporal =
            TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
        assert!(temporal.reset(&transposed_frame, 55).is_err(), "transposed frame must be rejected on reset");
        let t0 = temporal.reset(&frames[0], 55).unwrap();
        assert!(!t0.used_prior);
        assert!(
            temporal.detect_next(&transposed_frame, None).is_err(),
            "transposed frame must be rejected on detect_next"
        );
        let t1 = temporal.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();
        assert!(t1.used_prior);
        let t2 = temporal.detect_next(&frames[2], Some(&Action::Discrete(2))).unwrap();
        assert!(t2.used_prior);
        for d in t1.detections.iter().chain(&t2.detections).chain(&t2.anticipated_detections) {
            let cx = 0.5 * (d.bbox.x1 + d.bbox.x2);
            let cy = 0.5 * (d.bbox.y1 + d.bbox.y2);
            assert!(cx.is_finite() && cy.is_finite());
        }
        let ant_steps = temporal.anticipate(&[Action::Discrete(0), Action::Discrete(3)]).unwrap();
        assert_eq!(ant_steps.len(), 2);

        // 5. OmniReflexRunner: with/without prior + memory + GeoSpatial & ObjectRelations policies.
        let geo_ac = OmniActorCritic::new(small_sota_ac_cfg(&cfg, 24, 1, 2, 11), &mut Rng::seed(3101))
            .expect("GeoSpatial OmniActorCritic");
        let rel_cfg = OmniActorCriticConfig::ranked_for_model(&cfg).with_hidden_dim(24);
        assert_eq!(rel_cfg.feature_mode, OmniRlFeatureMode::ObjectRelations);
        let rel_ac = OmniActorCritic::new(rel_cfg, &mut Rng::seed(3102)).expect("ObjectRelations AC");

        let mut reflex = OmniReflexRunner::new(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(
            reflex.step(&model, Some(&geo_ac), &transposed_frame).is_err(),
            "transposed frame must be rejected by OmniReflexRunner"
        );
        let r0 = reflex.step(&model, Some(&geo_ac), &frames[0]).unwrap();
        assert!(!r0.used_prior);
        assert_eq!(r0.policy_scores.as_ref().unwrap().len(), 4);
        assert!(r0.policy_scores.as_ref().unwrap().iter().all(|v| v.is_finite()));

        reflex
            .set_world_prior(temporal.rollout_state().last_future.clone(), temporal.latest_memory().cloned());
        let r1 = reflex.step(&model, Some(&geo_ac), &frames[1]).unwrap();
        assert!(r1.used_prior);
        assert_eq!(r1.policy_scores.as_ref().unwrap().len(), 4);

        reflex.set_actor_only(true);
        let r2 = reflex.step(&model, Some(&rel_ac), &frames[2]).unwrap();
        assert!(r2.used_prior && !r2.is_q_values && r2.state_value.is_none());
        assert_eq!(r2.policy_scores.as_ref().unwrap().len(), 4);
        assert!(r2.policy_scores.as_ref().unwrap().iter().all(|v| v.is_finite()));

        // 6. ObjectAwareBranchScorer & ObjectRelations centroid X-vs-Y axis checks on non-square grids.
        let scorer_x = ObjectAwareBranchScorer::for_model(
            vec![OmniPlanObjective::AlignAxis {
                actor_class: "cls0".into(),
                target_class: "cls1".into(),
                axis: OmniAxis::X,
                weight: 1.0,
            }],
            &model,
        )
        .unwrap();
        // Place actor at (x=0.25*W, y=0.25*H) and target at (x=0.75*W, y=0.25*H):
        // X-distance normalized by W is exactly 0.5 -> AlignAxis::X score must be 0.5
        // (would be 1 - 0.5*W/H != 0.5 if H and W were swapped).
        let (wf, hf) = (w as f32, h as f32);
        let dets_align = vec![
            Detection {
                bbox: Xyxy::new(0.25 * wf - 2.0, 0.25 * hf - 2.0, 0.25 * wf + 2.0, 0.25 * hf + 2.0),
                score: 0.95,
                class: 0,
            },
            Detection {
                bbox: Xyxy::new(0.75 * wf - 2.0, 0.25 * hf - 2.0, 0.75 * wf + 2.0, 0.25 * hf + 2.0),
                score: 0.95,
                class: 1,
            },
        ];
        let sx = scorer_x.score_branch(&dets_align, [h, w], 0.0).unwrap();
        assert!((sx - 0.5).abs() < 1e-5, "{w}x{h}: AlignAxis::X score={sx}, expected 0.5");

        let scorer_y = ObjectAwareBranchScorer::for_model(
            vec![OmniPlanObjective::AlignAxis {
                actor_class: "cls0".into(),
                target_class: "cls1".into(),
                axis: OmniAxis::Y,
                weight: 1.0,
            }],
            &model,
        )
        .unwrap();
        let dets_align_y = vec![
            Detection {
                bbox: Xyxy::new(0.25 * wf - 2.0, 0.20 * hf - 2.0, 0.25 * wf + 2.0, 0.20 * hf + 2.0),
                score: 0.95,
                class: 0,
            },
            Detection {
                bbox: Xyxy::new(0.25 * wf - 2.0, 0.70 * hf - 2.0, 0.25 * wf + 2.0, 0.70 * hf + 2.0),
                score: 0.95,
                class: 1,
            },
        ];
        let sy = scorer_y.score_branch(&dets_align_y, [h, w], 0.0).unwrap();
        assert!((sy - 0.5).abs() < 1e-5, "{w}x{h}: AlignAxis::Y score={sy}, expected 0.5");

        let spec = OmniScale::TinyTest.spec();
        let (h3, w3) = (h / 8, w / 8);
        let mut s3_buf = vec![0.0f32; 3 * h3 * w3];
        // Put class-0 peak at far-right top (x = w3 - 1, y = 0) -> (mu_x = +1, mu_y = -1).
        s3_buf[w3 - 1] = 1.0;
        let fake_ctx = OmniPerceptionContext {
            n3: Tensor::zeros([1, spec.neck[0], h3, w3]),
            n4: Tensor::zeros([1, spec.neck[1], h / 16, w / 16]),
            n5: Tensor::zeros([1, spec.neck[2], h / 32, w / 32]),
            s3: Tensor::from_vec(s3_buf, [1, 3, h3, w3]).unwrap(),
            s4: Tensor::zeros([1, 3, h / 16, w / 16]),
            s5: Tensor::zeros([1, 3, h / 32, w / 32]),
            delta_n3: Tensor::zeros([1, spec.neck[0], h3, w3]),
            scene_vec: Tensor::zeros([1, 2 * spec.encoder[5]]),
        };
        let rel_feat =
            extract_rl_features_from_ctx_mode(&fake_ctx, None, OmniRlFeatureMode::ObjectRelations).unwrap();
        let rf = to_cpu_f32(rel_feat.as_tensor());
        // ObjectRelations starts with [g * mu_x (nc), g * mu_y (nc), ...]; for peak=1.0, g = 1 / 1.1.
        let g = 1.0f32 / 1.1;
        assert!((rf[0] - g).abs() < 1e-3, "{w}x{h}: expected mu_x*g={g}, got {}", rf[0]);
        assert!((rf[3] + g).abs() < 1e-3, "{w}x{h}: expected mu_y*g=-{g}, got {}", rf[3]);

        // Also check GeoSpatial RL features distinguish +x / -y on the same rectangular grid.
        let geo_feat =
            extract_rl_features_from_ctx_mode(&fake_ctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
        let gf = to_cpu_f32(geo_feat.as_tensor());
        assert!(gf.iter().all(|v| v.is_finite()));
        assert!(gf.iter().any(|&v| v > 0.5) && gf.iter().any(|&v| v < -0.5));
    }

    // 7. Rectangular 2-D RoPE attention axis check: forward_2d([1, 8, 4, 6]) must match explicit
    //    (h=4, w=6) RoPE indexing and differ strictly from transposed (h=6, w=4).
    {
        let _ng = no_grad();
        let mut rng = Rng::seed(2999);
        let rope = RoPE2d::new(4, 8, 8).unwrap();
        let attn = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        let x_hw = Tensor::randn([1, 8, 4, 6], 0.0, 0.5, &mut rng);
        let y_2d = attn.forward_2d(&x_hw, Some(&rope)).unwrap();
        let toks = x_hw.reshape([1, 8, 24]).unwrap().transpose(1, 2).unwrap();
        let y_ref = attn
            .forward_with(&toks, None, Some((&rope, 4, 6)), None, None)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([1, 8, 4, 6])
            .unwrap();
        let y_swapped = attn
            .forward_with(&toks, None, Some((&rope, 6, 4)), None, None)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([1, 8, 4, 6])
            .unwrap();
        assert_close(&y_2d, &y_ref, 1e-5, 1e-5, "forward_2d rectangular RoPE (4, 6) reference");
        let max_swap_diff = to_cpu_f32(&y_2d)
            .iter()
            .zip(to_cpu_f32(&y_swapped))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_swap_diff > 1e-2,
            "swapping (h, w) in RoPE2d must change attention output (got max_diff={max_swap_diff})"
        );
    }
}

#[test]
fn nonsquare_latent_omni_256x128_and_128x256_forward_rollout_and_temporal() {
    for (idx, [w, h]) in [[256usize, 128usize], [128usize, 256usize]].into_iter().enumerate() {
        let mut rng = Rng::seed(3200 + idx as u64 * 17);
        let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [w, h],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(vec!["a".into(), "b".into(), "c".into()])
        .with_latent(4, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
        assert_eq!(cfg.operating_size(), [w / 4, h / 4]);
        assert_eq!(cfg.detection_strides(), [32, 64, 128]);

        let omni = build_perturbed_model(cfg, 3210 + idx as u64);
        let latent = LatentOmniModel::new(omni, vae).unwrap();
        latent.eval();

        let frames: Vec<_> = (0..3u8).map(|p| make_test_image(w as u32, h as u32, p)).collect();
        let _ng = no_grad();
        let unit = Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut rng);
        let z = latent.vae().encode(&unit).unwrap();
        assert_eq!(z.dims(), &[1, 4, h / 4, w / 4]);
        let (head, neck, _) = latent.omni().forward_vision(&z).unwrap();
        assert_eq!(neck.n3.dims()[2..], [h / 32, w / 32]);
        assert_eq!(neck.n4.dims()[2..], [h / 64, w / 64]);
        assert_eq!(neck.n5.dims()[2..], [h / 128, w / 128]);
        check_head_anchor_levels(&head, w, h, [32, 64, 128]);

        let nms = NmsConfig { conf: 0.3, ..NmsConfig::default() };
        let _single_dets = latent.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

        let mut rollout = OmniRolloutEngine::new(latent, sample_euler(1, true), 99).unwrap();
        rollout.reset_frames(&frames[..2], Some(99)).unwrap();
        let step = rollout.step(&Action::Discrete(2)).unwrap();
        assert_eq!(step.raw_latent.dims(), &[1, 4, h / 4, w / 4]);
        assert_eq!(step.frame.dims(), &[1, 3, h, w]);
        let decoded = step.frame_image().unwrap();
        assert_eq!((decoded.width as usize, decoded.height as usize), (w, h));
        let _ant = step.anticipated_detections(rollout.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

        // TemporalDetectEngine on LatentOmniModel.
        let omni2 = rollout.omni_model().clone_weights().unwrap();
        let vae2 = rollout.model().vae().clone_weights().unwrap();
        let latent2 = LatentOmniModel::new(omni2, vae2).unwrap();
        latent2.eval();
        let mut temporal = TemporalDetectEngine::new(latent2, nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let t0 = temporal.reset(&frames[0], 99).unwrap();
        assert!(!t0.used_prior);
        let t1 = temporal.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();
        assert!(t1.used_prior);
        let ant = temporal.anticipate(&[Action::Discrete(0)]).unwrap();
        assert_eq!(ant.len(), 1);
    }
}

#[test]
fn nonsquare_objective_corner_boxes_and_trainer() {
    let arena_cls: Vec<String> =
        env_entity_classes("arena").unwrap().iter().map(|s| (*s).to_string()).collect();

    for (idx, [w, h]) in [[96usize, 64usize], [64usize, 96usize]].into_iter().enumerate() {
        // Asymmetric corner box: far-right-top on landscape, far-bottom-left on portrait.
        let (cx, cy, bw, bh) = if w > h { (0.90f32, 0.12f32, 0.10, 0.12) } else { (0.12, 0.90, 0.12, 0.10) };
        let corner_box = FrameBox { class_id: 0, cx, cy, w: bw, h: bh };
        let tiny_box = FrameBox { class_id: 1, cx: 0.25, cy: 0.75, w: 0.05, h: 0.05 };

        // 1. Verify build_object_weight_map places peak weight at (py = cy * H, px = cx * W)
        //    and NOT at the transposed coordinates (py = cx * H, px = cy * W).
        let wmap =
            build_object_weight_map(std::slice::from_ref(&vec![corner_box]), h, w, 1.5, 3.0, Device::Cpu)
                .unwrap();
        assert_eq!(wmap.dims(), &[1, 1, h, w]);
        let vals = to_cpu_f32(&wmap);
        let true_py = ((cy * h as f32).floor() as usize).min(h - 1);
        let true_px = ((cx * w as f32).floor() as usize).min(w - 1);
        let swap_py = ((cx * h as f32).floor() as usize).min(h - 1);
        let swap_px = ((cy * w as f32).floor() as usize).min(w - 1);
        let true_w = vals[true_py * w + true_px];
        let swap_w = vals[swap_py * w + swap_px];
        assert!(
            true_w > swap_w * 2.5,
            "{w}x{h}: expected corner weight at ({true_py},{true_px})={true_w} >> transposed ({swap_py},{swap_px})={swap_w}"
        );

        // 2. Verify corrupt_target_frames_with_boxes_in_space preserves non-square shape and
        //    knocks out the true corner (not the transposed corner) when targeting boxes.
        let clean = Tensor::full_with([1, 3, h, w], 0.75, DType::F32, Device::Cpu).unwrap();
        let mut saw_true_knockout = false;
        for seed in 0..16u64 {
            let (corrupt, did) = corrupt_target_frames_with_boxes_in_space(
                &clean,
                Some(std::slice::from_ref(&vec![corner_box])),
                1.0,
                true,
                &mut Rng::seed(4100 + seed),
            )
            .unwrap();
            assert!(did);
            assert_eq!(corrupt.dims(), &[1, 3, h, w]);
            let cvals = to_cpu_f32(&corrupt);
            let at_true = cvals[true_py * w + true_px];
            let at_swap = cvals[swap_py * w + swap_px];
            if at_true <= 0.0 && (at_swap - 0.75).abs() < 1e-4 {
                saw_true_knockout = true;
                break;
            }
        }
        assert!(
            saw_true_knockout,
            "{w}x{h}: expected box-targeted corruption at true corner, not transposed"
        );

        // 3. OmniObjective::compute_joint_step with full multi-task terms + subcell loss.
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [w, h],
            arena_cls.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_class_names(arena_cls.clone())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
        let model = build_perturbed_model(mcfg.clone(), 4200 + idx as u64);

        let obj_cfg = OmniObjectiveConfig {
            obj_flow_weight: 2.0,
            motion_flow_weight: 1.0,
            laplacian_flow_weight: 0.2,
            flow_straightness_weight: 0.1,
            subcell_weight: 0.25,
            temporal_corrupt_prob: 1.0,
            temporal_det_weight: 0.05,
            future_det_weight: 0.05,
            future_feat_weight: 0.05,
            ..OmniObjectiveConfig::default()
        };
        let obj = OmniObjective::new(obj_cfg).unwrap();
        let mut rng = Rng::seed(4300 + idx as u64);
        let x1 = Tensor::randn([2, 3, h, w], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([2, 6, h, w], 0.0, 0.5, &mut rng);
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let rew = Tensor::from_slice(&[0.5f32, -0.25], [2, 1]).unwrap();
        let done = Tensor::from_slice(&[0u32, 1], [2]).unwrap();
        let mem = Tensor::zeros([2, 8, h / 8, w / 8]);
        let boxes = vec![vec![corner_box, tiny_box], vec![corner_box]];
        let (loss, mem_out) = obj
            .compute_joint_step(
                &model,
                None,
                &x1,
                &ctx,
                &act,
                Some(&rew),
                Some(&done),
                Some(&boxes),
                Some(&boxes),
                Some(&mem),
                &mut rng,
            )
            .unwrap();
        let lv = loss.values();
        assert!(lv.total.is_finite(), "{w}x{h}: non-finite joint loss {lv:?}");
        assert!(lv.det.is_finite() && lv.flow.is_finite());
        assert_eq!(mem_out.as_ref().unwrap().dims(), &[2, 8, h / 8, w / 8]);
        let grads = loss.total.backward().unwrap();
        assert!(
            model.named_parameters().iter().any(|(_, p)| grads.get(p).is_some()),
            "{w}x{h}: expected gradients from joint objective"
        );

        // 3b. Direct pixel-space detection target orientation check via input gradients:
        //     On a single-box vision step with asymmetric `corner_box`, TAL assigns positives to
        //     the true corner rather than the transposed corner, concentrating |d(loss)/dx| there.
        {
            let x_var = Tensor::zeros([1, 3, h, w]).requires_grad_();
            let target =
                [[0.0, corner_box.class_id as f32, corner_box.cx, corner_box.cy, corner_box.w, corner_box.h]];
            let v_loss = obj.compute_vision_only_step(&model, &x_var, &target).unwrap();
            let v_grads = v_loss.total.backward().unwrap();
            let gx = to_cpu_f32(v_grads.get(&x_var).expect("input grad"));
            let patch_energy = |cy_px: usize, cx_px: usize| -> f32 {
                let y0 = cy_px.saturating_sub(8);
                let y1 = (cy_px + 9).min(h);
                let x0 = cx_px.saturating_sub(8);
                let x1 = (cx_px + 9).min(w);
                let mut sum = 0.0f32;
                for c in 0..3 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            sum += gx[(c * h + y) * w + x].abs();
                        }
                    }
                }
                sum
            };
            let true_e = patch_energy(true_py, true_px);
            let swap_e = patch_energy(swap_py, swap_px);
            assert!(
                true_e > swap_e * 2.0,
                "{w}x{h}: expected pixel-space det grad at true corner ({true_py},{true_px})={true_e} >> transposed ({swap_py},{swap_px})={swap_e}"
            );
        }

        // 4. OmniTrainer::new_world + run(1 epoch with validation) on synthetic non-square arena dataset.
        let ds_dir = TestDir::new(&format!("omni-ns-ds-{w}x{h}"));
        let run_dir = TestDir::new(&format!("omni-ns-run-{w}x{h}"));
        let synth = WorldSynthConfig {
            environment: "arena".into(),
            episodes: 4,
            val_fraction: 0.25,
            resolution: [w as u32, h as u32],
            max_steps: 5,
            seed: 4400 + idx as u64,
            include_boxes: true,
            ..WorldSynthConfig::default()
        };
        write_world_synth(&synth, ds_dir.path()).unwrap();
        let split = open_world(ds_dir.path()).unwrap();
        let train_ds: Arc<dyn WorldDataset> = Arc::new(split.train);
        let val_ds: Option<Arc<dyn WorldDataset>> =
            (!split.val.is_empty()).then(|| Arc::new(split.val) as Arc<dyn WorldDataset>);

        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 1,
            batch_size: 2,
            val_every: 1,
            val_episodes: 1,
            val_horizon: 2,
            best_metric: OmniBestMetric::joint_balanced(),
            sample: SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true),
            use_ema: false,
            seed: 4500 + idx as u64,
            ..OmniTrainConfig::default()
        };
        let mut trainer =
            OmniTrainer::new_world(model, train_ds, val_ds, tcfg, Some(run_dir.path().to_path_buf()))
                .unwrap();
        let mut reports = Vec::new();
        let summary = trainer.run(None, Some(&mut |r| reports.push(r.clone()))).unwrap();
        assert_eq!(summary.epochs_completed, 1);
        assert_eq!(reports.len(), 1);
        let rep = &reports[0];
        assert!(rep.train_loss.is_finite(), "{w}x{h}: train_loss non-finite");
        assert!(
            rep.val_psnr_1step.is_some_and(f32::is_finite),
            "{w}x{h}: expected finite val_psnr_1step, got {:?}",
            rep.val_psnr_1step
        );
        assert!(
            rep.val_det_loss.is_some_and(f32::is_finite),
            "{w}x{h}: expected finite val_det_loss, got {:?}",
            rep.val_det_loss
        );
        assert!(
            rep.val_map50.is_some_and(f32::is_finite),
            "{w}x{h}: expected finite val_map50, got {:?}",
            rep.val_map50
        );
    }
}

#[test]
fn gpu_nonsquare_96x64_parity_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();

    // 1. CPU vs GPU parity on both landscape [96, 64] and portrait [64, 96].
    for (idx, [w, h]) in [[96usize, 64usize], [64usize, 96usize]].into_iter().enumerate() {
        let mut rng = Rng::seed(5100 + idx as u64);
        let cfg = nonsquare_model_cfg(w, h, 3, 2, 4);
        let cpu_model = build_perturbed_model(cfg, 5110 + idx as u64);
        cpu_model.eval();
        let gpu_model = clone_eval_on(&cpu_model, dev, DType::F32);

        let x_c = Tensor::randn([1, 3, h, w], 0.0, 0.5, &mut rng);
        let ctx_c = Tensor::randn([1, 6, h, w], 0.0, 0.5, &mut rng);
        let t_c = Tensor::from_slice(&[0.3f32], [1]).unwrap();
        let tau_c = Tensor::from_slice(&[0.05f32], [1]).unwrap();
        let act_c = Tensor::from_vec(vec![1u32, 2], [1, 2]).unwrap();
        let mem_c = Tensor::randn([1, 8, h / 8, w / 8], 0.0, 0.3, &mut rng);
        let prior_c = make_future_pyramid(1, h, w, 0.4, &mut rng);

        let _ng = no_grad();
        let (hv_c, _, _) = cpu_model.forward_vision_with_prior(&x_c, &prior_c).unwrap();
        let mv = |t: &Tensor| t.to_device(dev).unwrap();
        let prior_g =
            folo_omni::FuturePyramid { f3: mv(&prior_c.f3), f4: mv(&prior_c.f4), f5: mv(&prior_c.f5) };
        let (hv_g, _, _) = gpu_model.forward_vision_with_prior(&mv(&x_c), &prior_g).unwrap();
        assert_close(&hv_g.box_raw, &hv_c.box_raw, 4e-3, 4e-3, &format!("gpu vision box {w}x{h}"));
        assert_close(&hv_g.cls_raw, &hv_c.cls_raw, 4e-3, 4e-3, &format!("gpu vision cls {w}x{h}"));

        let dyn_c = cpu_model
            .predict_velocity_omni(&x_c, &ctx_c, &t_c, &tau_c, &act_c, Some(&mem_c), None, true)
            .unwrap();
        let dyn_g = gpu_model
            .predict_velocity_omni(
                &mv(&x_c),
                &mv(&ctx_c),
                &mv(&t_c),
                &mv(&tau_c),
                &mv(&act_c),
                Some(&mv(&mem_c)),
                None,
                true,
            )
            .unwrap();
        assert_close(&dyn_g.velocity, &dyn_c.velocity, 4e-3, 4e-3, &format!("gpu vel {w}x{h}"));
        assert_close(
            &dyn_g.future_pyramid.as_ref().unwrap().f3,
            &dyn_c.future_pyramid.as_ref().unwrap().f3,
            4e-3,
            4e-3,
            &format!("gpu f3 {w}x{h}"),
        );
    }

    // 2. GPU ForwardPlans replay verification on non-square [96, 64] across all 5 inference runtimes,
    //    with raised P3 cls bias so GPU vs CPU and eager vs replay checks verify non-empty boxes.
    let [w, h] = [96usize, 64usize];
    let cfg = nonsquare_model_cfg(w, h, 3, 2, 4).with_o2o_head(false);
    let base_cpu = build_perturbed_model(cfg.clone(), 5200);
    base_cpu.eval();
    for (name, p) in base_cpu.named_parameters() {
        if name.contains("detect_head.cls.p3.out.bias") {
            let _ng = no_grad();
            p.copy_from(&Tensor::full(p.shape().clone(), 0.8)).unwrap();
        }
    }
    let gpu_model = clone_eval_on(&base_cpu, dev, DType::F32);
    let frames: Vec<_> = (0..5u8).map(|p| make_test_image(w as u32, h as u32, p)).collect();
    let nms = NmsConfig { conf: 0.25, ..NmsConfig::default() };

    let mut saw_right_half_box = false;
    for f in &frames[..3] {
        let gpu_dets = gpu_model.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let cpu_dets = base_cpu.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!gpu_dets.is_empty(), "expected non-empty detections on 96x64");
        assert_eq!(gpu_dets.len(), cpu_dets.len(), "GPU vs CPU detection count mismatch on 96x64");
        for (gd, cd) in gpu_dets.iter().zip(&cpu_dets) {
            assert_eq!(gd.class, cd.class, "GPU vs CPU class mismatch on 96x64");
            assert!((gd.score - cd.score).abs() < 2e-2, "score mismatch: {gd:?} vs {cd:?}");
            assert!((gd.bbox.x1 - cd.bbox.x1).abs() < 0.5, "x1 mismatch: {gd:?} vs {cd:?}");
            assert!((gd.bbox.y1 - cd.bbox.y1).abs() < 0.5, "y1 mismatch: {gd:?} vs {cd:?}");
            assert!((gd.bbox.x2 - cd.bbox.x2).abs() < 0.5, "x2 mismatch: {gd:?} vs {cd:?}");
            assert!((gd.bbox.y2 - cd.bbox.y2).abs() < 0.5, "y2 mismatch: {gd:?} vs {cd:?}");
            if 0.5 * (gd.bbox.x1 + gd.bbox.x2) > h as f32 {
                saw_right_half_box = true;
            }
        }
    }
    assert!(saw_right_half_box, "GPU sparse-candidate decode on 96x64 must emit boxes with cx > H");
    assert!(
        gpu_model.vision_plan_replays() >= 1,
        "expected >= 1 vision ForwardPlans replay on 96x64 (refusal={:?})",
        gpu_model.vision_plan_refusal()
    );

    // Also verify O2O (PeakSuppress) GPU ForwardPlans replay on non-square [96, 64] (odd P5 width = 3).
    let o2o_cpu = build_perturbed_model(nonsquare_model_cfg(w, h, 3, 2, 4), 5201);
    o2o_cpu.eval();
    let o2o_gpu = clone_eval_on(&o2o_cpu, dev, DType::F32);
    for f in &frames[..3] {
        let _ = o2o_gpu.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    }
    assert!(
        o2o_gpu.vision_plan_replays() >= 1,
        "expected >= 1 O2O vision ForwardPlans replay on 96x64 (refusal={:?})",
        o2o_gpu.vision_plan_refusal()
    );

    let mut rollout =
        OmniRolloutEngine::new(clone_eval_on(&base_cpu, dev, DType::F32), sample_euler(1, true), 601)
            .unwrap();
    rollout.reset_frames(&frames[..2], Some(601)).unwrap();
    for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)] {
        let st = rollout.step(&a).unwrap();
        assert_eq!(st.frame.dims(), &[1, 3, h, w]);
    }
    assert!(rollout.plan_replays() >= 1, "expected >= 1 OmniRolloutEngine plan replay on 96x64");

    // BatchedOmniRolloutEngine GPU ForwardPlans replay on portrait [64, 96].
    let [pw, ph] = [64usize, 96usize];
    let p_cpu = build_perturbed_model(nonsquare_model_cfg(pw, ph, 3, 2, 4).with_o2o_head(false), 5202);
    p_cpu.eval();
    let p_frames: Vec<_> = (0..3u8).map(|p| make_test_image(pw as u32, ph as u32, p)).collect();
    let mut batched =
        BatchedOmniRolloutEngine::new(clone_eval_on(&p_cpu, dev, DType::F32), sample_euler(1, true), 2, 603)
            .unwrap();
    batched.reset_broadcast(&p_frames[..2], &[Action::Discrete(0)], Some(603)).unwrap();
    for _ in 0..3 {
        let bst = batched.step_batch(&[Action::Discrete(0), Action::Discrete(1)]).unwrap();
        assert_eq!(bst.frames.as_ref().unwrap().dims(), &[2, 3, ph, pw]);
    }
    assert!(batched.plan_replays() >= 1, "expected >= 1 BatchedOmniRolloutEngine plan replay on 64x96");

    let mut temporal = TemporalDetectEngine::new(
        clone_eval_on(&base_cpu, dev, DType::F32),
        nms.clone(),
        DEFAULT_IOU_FUSION_ALPHA,
    )
    .unwrap();
    temporal.reset(&frames[0], 602).unwrap();
    for f in &frames[1..5] {
        let out = temporal.detect_next(f, Some(&Action::Discrete(1))).unwrap();
        assert!(out.used_prior);
    }
    assert!(temporal.plan_replays() >= 1, "expected >= 1 TemporalDetectEngine plan replay on 96x64");

    let mut ac = OmniActorCritic::new(small_sota_ac_cfg(&cfg, 24, 1, 2, 11), &mut Rng::seed(5250)).unwrap();
    ac.to_device(dev).unwrap();
    ac.eval();
    let mut reflex = OmniReflexRunner::new(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    reflex.set_world_prior(temporal.rollout_state().last_future.clone(), temporal.latest_memory().cloned());
    for f in &frames[..4] {
        let out = reflex.step(&gpu_model, Some(&ac), f).unwrap();
        assert!(out.used_prior);
    }
    assert!(
        reflex.plan_replays() >= 1,
        "expected >= 1 OmniReflexRunner plan replay on 96x64 (refusal={:?})",
        reflex.plan_refusal()
    );
}
