//! End-to-end non-square aspect ratio (landscape 3:2 `[96, 64]`, 2:1 `[128, 64]`, `[256, 128]`,
//! and portrait 2:3 `[64, 96]`, `[128, 256]`) integration tests for `folo-omni`.

use std::sync::Arc;

use crate::common::*;
use folo_api::{OmniAxis, OmniPlanObjective, OmniTrainMode};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, WorldDataset};
use folo_nn::{Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};
use folo_test_support::TestDir;
use folo_vision::boxes::Xyxy;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_world::{OdeSolver, SpatialCodec, WorldVae, WorldVaeConfig};

use folo_omni::{
    BatchedPriorMode, LatentOmniModel, ObjectAwareBranchScorer, OmniActorCriticConfig, OmniBestMetric,
    OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniPerceptionContext, OmniReflexRunner,
    OmniRlFeatureMode, OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta, build_object_weight_map,
    corrupt_target_frames_with_boxes_in_space, extract_rl_features_from_ctx_mode, load_omni_weights,
    save_omni_weights,
};

fn nonsquare_model_cfg(w: usize, h: usize, nc: usize, ctx_len: usize, num_actions: usize) -> OmniModelConfig {
    tiny_disc_cfg([w, h], nc, ctx_len, num_actions)
        .with_class_names((0..nc).map(|i| format!("cls{i}")).collect())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_o2o_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
}

fn check_head_anchor_levels(
    head: &folo_vision::model::v2::HeadOutputV2,
    w_px: usize,
    h_px: usize,
    strides: [u32; 3],
) {
    assert_eq!(head.anchors.levels.len(), 3);
    for (lvl, &s) in head.anchors.levels.iter().zip(&strides) {
        assert_eq!((lvl.height, lvl.width, lvl.stride), (h_px / s as usize, w_px / s as usize, s));
    }
    let total: usize = strides.iter().map(|&s| (h_px / s as usize) * (w_px / s as usize)).sum();
    assert_eq!((head.anchors.len(), head.box_raw.dims()[2], head.cls_raw.dims()[2]), (total, total, total));
}

#[test]
fn nonsquare_model_forward_backward_and_folo_roundtrip() {
    let dir = TestDir::new("omni-nonsquare-io");
    let spec = OmniScale::TinyTest.spec();

    for (idx, [w, h]) in [[96usize, 64usize], [128, 64], [64, 96]].into_iter().enumerate() {
        let mut rng = Rng::seed(1601 + idx as u64 * 37);
        let cfg = nonsquare_model_cfg(w, h, 3, 2, 5);
        assert_eq!((cfg.image_size, cfg.operating_size()), ([w, h], [w, h]));
        let model = new_perturbed_model(cfg.clone(), 1610 + idx as u64);

        let x = Tensor::randn([2, 3, h, w], 0.0, 0.5, &mut rng).requires_grad_();
        let ctx = Tensor::randn([2, 6, h, w], 0.0, 0.5, &mut rng);
        let t = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
        let tau = Tensor::from_slice(&[0.05f32, 0.10], [2]).unwrap();
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let mem = Tensor::randn([2, 8, h / 8, w / 8], 0.0, 0.3, &mut rng);

        // 1. Perception encoder, neck, detect head, and predictive fusion shapes.
        let pyr = model.encoder.forward(&x).unwrap();
        for (got, want) in [
            (pyr.s0.dims(), [2, spec.encoder[0], h, w]),
            (pyr.s1.dims(), [2, spec.encoder[1], h / 2, w / 2]),
            (pyr.s2.dims(), [2, spec.encoder[2], h / 4, w / 4]),
            (pyr.p3.dims(), [2, spec.encoder[3], h / 8, w / 8]),
            (pyr.p4.dims(), [2, spec.encoder[4], h / 16, w / 16]),
            (pyr.p5.dims(), [2, spec.encoder[5], h / 32, w / 32]),
        ] {
            assert_eq!(got, &want);
        }

        let (head, neck, cls_maps) = model.forward_vision(&x).unwrap();
        assert_eq!(neck.n3.dims(), &[2, spec.neck[0], h / 8, w / 8]);
        assert_eq!(neck.n4.dims(), &[2, spec.neck[1], h / 16, w / 16]);
        assert_eq!(neck.n5.dims(), &[2, spec.neck[2], h / 32, w / 32]);
        for (lvl, s) in [8, 16, 32].into_iter().enumerate() {
            assert_eq!(cls_maps[lvl].dims(), &[2, 3, h / s, w / s]);
        }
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
        assert_all_finite(dx, "dx");
        assert_grad_prefixes_nonzero(
            &model,
            &grads,
            &[
                "encoder.",
                "neck.",
                "detect_head.",
                "predictive_gate.",
                "object_prior.",
                "dynamics.",
                "future_adapter.",
            ],
            &format!("{w}x{h}"),
        );

        // 4. `.folo` save/load round-trip preserves [w, h] and reproduces outputs bit-identically.
        model.eval();
        let path = dir.path().join(format!("omni_{w}x{h}.folo"));
        let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 2, Some(disc_space(5))).unwrap();
        save_omni_weights(&path, &model, &meta, None).unwrap();
        let (reloaded, reloaded_meta) = load_omni_weights(&path).unwrap();
        assert_eq!((reloaded_meta.model.image_size, reloaded.config().image_size), ([w, h], [w, h]));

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
        let model = new_perturbed_model(cfg.clone(), 2100 + idx as u64);
        model.eval();

        // 1. Explicit X-vs-Y anchor grid & asymmetric 4-side DFL box decoding check.
        {
            let _ng = no_grad();
            let (mut head, _, _) = model.forward_vision(&Tensor::zeros([1, 3, h, w])).unwrap();
            let (p3_h, p3_w, total_a, rm) = (h / 8, w / 8, head.anchors.len(), cfg.reg_max);
            let (target_x, target_y) = if w > h { (p3_w - 2, 2usize) } else { (2usize, p3_h - 2) };
            let target_idx = target_y * p3_w + target_x;
            let mut cls_vals = vec![-12.0f32; 3 * total_a];
            cls_vals[target_idx] = 8.0;
            head.cls_raw = Tensor::from_vec(cls_vals, [1, 3, total_a]).unwrap();
            let mut box_vals = vec![-30.0f32; 4 * rm * total_a];
            for (side, &bin) in [1usize, 2, 3, 0].iter().enumerate() {
                box_vals[(side * rm + bin) * total_a + target_idx] = 30.0;
            }
            head.box_raw = Tensor::from_vec(box_vals, [1, 4 * rm, total_a]).unwrap();
            head.iou_raw = None;
            let dets = head.detections(&nms_conf(0.5), 0.0).unwrap().pop().unwrap();
            assert_eq!(dets.len(), 1, "expected 1 box at extreme anchor for {w}x{h}");
            let (ax, ay) = ((target_x as f32 + 0.5) * 8.0, (target_y as f32 + 0.5) * 8.0);
            assert_box_close(dets[0].bbox, Xyxy::new(ax - 8.0, ay - 16.0, ax + 24.0, ay), 1e-2, "dfl box");
            if w > h {
                assert!(dets[0].bbox.x2 > h as f32);
            } else {
                assert!(dets[0].bbox.y2 > w as f32);
            }
        }

        let frames = test_frames(w as u32, h as u32, 4);
        let transposed_frame = make_test_image(h as u32, w as u32, 9);
        let nms = nms_conf(0.25);

        // 2. OmniRolloutEngine.
        let mut rollout = rollout_reset(model.clone_weights().unwrap(), &frames[..2], 1, true, 42);
        let step = rollout.step(&Action::Discrete(1)).unwrap();
        assert_eq!(step.frame.dims(), &[1, 3, h, w]);
        let out_img = step.frame_image().unwrap();
        assert_eq!((out_img.width as usize, out_img.height as usize), (w, h));
        let _ = step.anticipated_detections(rollout.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

        // 3. BatchedOmniRolloutEngine: FullEncode + FuturePyramidReuse + step_batch_latents + decode.
        let mut batched = batched_eng(model.clone_weights().unwrap(), 3, 1, true, 77);
        batched.reset_broadcast(&frames[..2], &[Action::Discrete(0)], Some(77)).unwrap();
        let actions = disc_acts(&[0, 1, 2]);
        let b_step = batched.step_batch(&actions).unwrap();
        assert_eq!(
            (b_step.frames.as_ref().unwrap().dims(), b_step.raw_latents.dims()),
            (&[3, 3, h, w][..], &[3, 3, h, w][..])
        );
        assert_eq!(
            batched
                .decode_branch_detections(
                    b_step.future_pyramid.as_ref().unwrap(),
                    &nms,
                    DEFAULT_IOU_FUSION_ALPHA
                )
                .unwrap()
                .len(),
            3
        );
        batched.set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let b_lat = batched.step_batch_latents(&actions).unwrap();
        assert!(b_lat.frames.is_none() && b_lat.raw_latents.dims() == [3, 3, h, w]);
        assert_eq!(
            batched
                .decode_branch_detections(
                    b_lat.future_pyramid.as_ref().unwrap(),
                    &nms,
                    DEFAULT_IOU_FUSION_ALPHA
                )
                .unwrap()
                .len(),
            3
        );

        // 4. TemporalDetectEngine.
        let mut temporal = td_eng(model.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA);
        assert!(temporal.reset(&transposed_frame, 55).is_err());
        assert!(!temporal.reset(&frames[0], 55).unwrap().used_prior);
        assert!(temporal.detect_next(&transposed_frame, None).is_err());
        let t1 = temporal.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();
        let t2 = temporal.detect_next(&frames[2], Some(&Action::Discrete(2))).unwrap();
        assert!(t1.used_prior && t2.used_prior);
        for d in t1.detections.iter().chain(&t2.detections).chain(&t2.anticipated_detections) {
            assert!((d.bbox.x1 + d.bbox.x2).is_finite() && (d.bbox.y1 + d.bbox.y2).is_finite());
        }
        assert_eq!(temporal.anticipate(&disc_acts(&[0, 3])).unwrap().len(), 2);

        // 5. OmniReflexRunner with GeoSpatial & ObjectRelations policies.
        let geo_ac = new_ac(small_sota_ac_cfg(&cfg, 24, 1, 2, 11), 3101);
        let rel_cfg = OmniActorCriticConfig::ranked_for_model(&cfg).with_hidden_dim(24);
        assert_eq!(rel_cfg.feature_mode, OmniRlFeatureMode::ObjectRelations);
        let rel_ac = new_ac(rel_cfg, 3102);

        let mut reflex = OmniReflexRunner::new(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(reflex.step(&model, Some(&geo_ac), &transposed_frame).is_err());
        let r0 = reflex.step(&model, Some(&geo_ac), &frames[0]).unwrap();
        assert!(!r0.used_prior && r0.policy_scores.as_ref().unwrap().len() == 4);
        assert!(r0.policy_scores.as_ref().unwrap().iter().all(|v| v.is_finite()));

        reflex
            .set_world_prior(temporal.rollout_state().last_future.clone(), temporal.latest_memory().cloned());
        let r1 = reflex.step(&model, Some(&geo_ac), &frames[1]).unwrap();
        assert!(r1.used_prior && r1.policy_scores.as_ref().unwrap().len() == 4);

        reflex.set_actor_only(true);
        let r2 = reflex.step(&model, Some(&rel_ac), &frames[2]).unwrap();
        assert!(r2.used_prior && !r2.is_q_values && r2.state_value.is_none());
        assert_eq!(r2.policy_scores.as_ref().unwrap().len(), 4);
        assert!(r2.policy_scores.as_ref().unwrap().iter().all(|v| v.is_finite()));

        // 6. ObjectAwareBranchScorer & ObjectRelations centroid X-vs-Y axis checks.
        let (wf, hf) = (w as f32, h as f32);
        for (axis, dets_align) in [
            (
                OmniAxis::X,
                vec![
                    det_center(0, 0.95, 0.25 * wf, 0.25 * hf, 2.0),
                    det_center(1, 0.95, 0.75 * wf, 0.25 * hf, 2.0),
                ],
            ),
            (
                OmniAxis::Y,
                vec![
                    det_center(0, 0.95, 0.25 * wf, 0.20 * hf, 2.0),
                    det_center(1, 0.95, 0.25 * wf, 0.70 * hf, 2.0),
                ],
            ),
        ] {
            let scorer = ObjectAwareBranchScorer::for_model(
                vec![OmniPlanObjective::AlignAxis {
                    actor_class: "cls0".into(),
                    target_class: "cls1".into(),
                    axis,
                    weight: 1.0,
                }],
                &model,
            )
            .unwrap();
            let s = scorer.score_branch(&dets_align, [h, w], 0.0).unwrap();
            assert!((s - 0.5).abs() < 1e-5, "{w}x{h} {axis:?}: score={s}, expected 0.5");
        }

        let spec = OmniScale::TinyTest.spec();
        let (h3, w3) = (h / 8, w / 8);
        let mut s3_buf = vec![0.0f32; 3 * h3 * w3];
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
        let rf = to_cpu_f32(
            extract_rl_features_from_ctx_mode(&fake_ctx, None, OmniRlFeatureMode::ObjectRelations)
                .unwrap()
                .as_tensor(),
        );
        let g = 1.0f32 / 1.1;
        assert!((rf[0] - g).abs() < 1e-3 && (rf[3] + g).abs() < 1e-3);
        let gf = to_cpu_f32(
            extract_rl_features_from_ctx_mode(&fake_ctx, None, OmniRlFeatureMode::GeoSpatial)
                .unwrap()
                .as_tensor(),
        );
        assert!(
            gf.iter().all(|v| v.is_finite()) && gf.iter().any(|&v| v > 0.5) && gf.iter().any(|&v| v < -0.5)
        );
    }

    // 7. Rectangular 2-D RoPE attention axis check.
    {
        let _ng = no_grad();
        let mut rng = Rng::seed(2999);
        let rope = RoPE2d::new(4, 8, 8).unwrap();
        let attn = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        let x_hw = Tensor::randn([1, 8, 4, 6], 0.0, 0.5, &mut rng);
        let y_2d = attn.forward_2d(&x_hw, Some(&rope)).unwrap();
        let toks = x_hw.reshape([1, 8, 24]).unwrap().transpose(1, 2).unwrap();
        let run_rope = |rh, rw| {
            attn.forward_with(&toks, None, Some((&rope, rh, rw)), None, None)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([1, 8, 4, 6])
                .unwrap()
        };
        let y_ref = run_rope(4, 6);
        let y_swapped = run_rope(6, 4);
        assert_close(&y_2d, &y_ref, 1e-5, 1e-5, "forward_2d rectangular RoPE (4, 6) reference");
        assert!(tensor_max_abs(&y_2d, &y_swapped) > 1e-2);
    }
}

#[test]
fn nonsquare_latent_omni_256x128_and_128x256_forward_rollout_and_temporal() {
    for (idx, [w, h]) in [[256usize, 128usize], [128usize, 256usize]].into_iter().enumerate() {
        let mut rng = Rng::seed(3200 + idx as u64 * 17);
        let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
        let cfg = tiny_disc_cfg([w, h], 3, 2, 4)
            .with_class_names(vec!["a".into(), "b".into(), "c".into()])
            .with_latent(4, 4)
            .with_memory_channels(8)
            .with_reward_done(true)
            .with_object_prior(true)
            .with_predictive_fusion(true);
        assert_eq!((cfg.operating_size(), cfg.detection_strides()), ([w / 4, h / 4], [32, 64, 128]));

        let latent = LatentOmniModel::new(new_perturbed_model(cfg, 3210 + idx as u64), vae).unwrap();
        latent.eval();

        let frames = test_frames(w as u32, h as u32, 3);
        let _ng = no_grad();
        let z = latent.vae().encode(&Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut rng)).unwrap();
        assert_eq!(z.dims(), &[1, 4, h / 4, w / 4]);
        let (head, neck, _) = latent.omni().forward_vision(&z).unwrap();
        assert_eq!(
            (&neck.n3.dims()[2..], &neck.n4.dims()[2..], &neck.n5.dims()[2..]),
            (&[h / 32, w / 32][..], &[h / 64, w / 64][..], &[h / 128, w / 128][..])
        );
        check_head_anchor_levels(&head, w, h, [32, 64, 128]);

        let nms = nms_conf(0.3);
        let _ = latent.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

        let mut rollout = rollout_reset(latent, &frames[..2], 1, true, 99);
        let step = rollout.step(&Action::Discrete(2)).unwrap();
        assert_eq!(
            (step.raw_latent.dims(), step.frame.dims()),
            (&[1, 4, h / 4, w / 4][..], &[1, 3, h, w][..])
        );
        let decoded = step.frame_image().unwrap();
        assert_eq!((decoded.width as usize, decoded.height as usize), (w, h));
        let _ = step.anticipated_detections(rollout.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

        let latent2 = LatentOmniModel::new(
            rollout.omni_model().clone_weights().unwrap(),
            rollout.model().vae().clone_weights().unwrap(),
        )
        .unwrap();
        latent2.eval();
        let mut temporal = td_eng(latent2, &nms, DEFAULT_IOU_FUSION_ALPHA);
        assert!(!temporal.reset(&frames[0], 99).unwrap().used_prior);
        assert!(temporal.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap().used_prior);
        assert_eq!(temporal.anticipate(&[Action::Discrete(0)]).unwrap().len(), 1);
    }
}

#[test]
fn nonsquare_objective_corner_boxes_and_trainer() {
    let arena_cls = arena_classes();

    for (idx, [w, h]) in [[96usize, 64usize], [64usize, 96usize]].into_iter().enumerate() {
        let (cx, cy, bw, bh) = if w > h { (0.90f32, 0.12f32, 0.10, 0.12) } else { (0.12, 0.90, 0.12, 0.10) };
        let corner_box = mk_box(0, cx, cy, bw, bh);
        let tiny_box = mk_box(1, 0.25, 0.75, 0.05, 0.05);

        // 1. build_object_weight_map peak at true corner vs transposed.
        let wmap =
            build_object_weight_map(std::slice::from_ref(&vec![corner_box]), h, w, 1.5, 3.0, Device::Cpu)
                .unwrap();
        assert_eq!(wmap.dims(), &[1, 1, h, w]);
        let vals = to_cpu_f32(&wmap);
        let true_py = ((cy * h as f32).floor() as usize).min(h - 1);
        let true_px = ((cx * w as f32).floor() as usize).min(w - 1);
        let swap_py = ((cx * h as f32).floor() as usize).min(h - 1);
        let swap_px = ((cy * w as f32).floor() as usize).min(w - 1);
        assert!(vals[true_py * w + true_px] > vals[swap_py * w + swap_px] * 2.5);

        // 2. corrupt_target_frames_with_boxes_in_space knocks out true corner.
        let clean = Tensor::full_with([1, 3, h, w], 0.75, DType::F32, Device::Cpu).unwrap();
        let saw_true_knockout = (0..16u64).any(|seed| {
            let (corrupt, did) = corrupt_target_frames_with_boxes_in_space(
                &clean,
                Some(std::slice::from_ref(&vec![corner_box])),
                1.0,
                true,
                &mut Rng::seed(4100 + seed),
            )
            .unwrap();
            assert!(did && corrupt.dims() == [1, 3, h, w]);
            let cvals = to_cpu_f32(&corrupt);
            cvals[true_py * w + true_px] <= 0.0 && (cvals[swap_py * w + swap_px] - 0.75).abs() < 1e-4
        });
        assert!(saw_true_knockout, "{w}x{h}: expected box-targeted corruption at true corner");

        // 3. OmniObjective::compute_joint_step + pixel-space det grad orientation.
        let mcfg = tiny_disc_cfg([w, h], arena_cls.len(), 2, 9)
            .with_class_names(arena_cls.clone())
            .with_memory_channels(8)
            .with_reward_done(true)
            .with_iou_head(true)
            .with_object_prior(true)
            .with_predictive_fusion(true);
        let model = new_perturbed_model(mcfg, 4200 + idx as u64);

        let obj = OmniObjective::new(OmniObjectiveConfig {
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
        })
        .unwrap();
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
        assert!(lv.total.is_finite() && lv.det.is_finite() && lv.flow.is_finite());
        assert_eq!(mem_out.as_ref().unwrap().dims(), &[2, 8, h / 8, w / 8]);
        let grads = loss.total.backward().unwrap();
        assert!(model.named_parameters().iter().any(|(_, p)| grads.get(p).is_some()));

        // 3b. Direct pixel-space detection target orientation check via input gradients.
        {
            let x_var = Tensor::zeros([1, 3, h, w]).requires_grad_();
            let target =
                [[0.0, corner_box.class_id as f32, corner_box.cx, corner_box.cy, corner_box.w, corner_box.h]];
            let v_grads =
                obj.compute_vision_only_step(&model, &x_var, &target).unwrap().total.backward().unwrap();
            let gx = to_cpu_f32(v_grads.get(&x_var).expect("input grad"));
            let gx = gx.as_slice();
            let patch_energy = |cy_px: usize, cx_px: usize| -> f32 {
                let (y0, y1) = (cy_px.saturating_sub(8), (cy_px + 9).min(h));
                let (x0, x1) = (cx_px.saturating_sub(8), (cx_px + 9).min(w));
                (0..3)
                    .flat_map(|c| {
                        (y0..y1).flat_map(move |y| (x0..x1).map(move |x| gx[(c * h + y) * w + x].abs()))
                    })
                    .sum()
            };
            assert!(patch_energy(true_py, true_px) > patch_energy(swap_py, swap_px) * 2.0);
        }

        // 4. OmniTrainer::new_world + run(1 epoch with validation).
        let ds_dir = TestDir::new(&format!("omni-ns-ds-{w}x{h}"));
        let run_dir = TestDir::new(&format!("omni-ns-run-{w}x{h}"));
        let split = write_arena(&ds_dir, 4, 0.25, [w as u32, h as u32], 5, true, 4400 + idx as u64);
        let val_ds = (!split.val.is_empty()).then(|| Arc::new(split.val) as Arc<dyn WorldDataset>);
        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 1,
            batch_size: 2,
            val_every: 1,
            val_episodes: 1,
            val_horizon: 2,
            best_metric: OmniBestMetric::joint_balanced(),
            sample: sample_euler(1, true),
            use_ema: false,
            seed: 4500 + idx as u64,
            ..OmniTrainConfig::default()
        };
        let mut trainer = OmniTrainer::new_world(
            model,
            Arc::new(split.train),
            val_ds,
            tcfg,
            Some(run_dir.path().to_path_buf()),
        )
        .unwrap();
        let mut reports = Vec::new();
        let summary = trainer.run(None, Some(&mut |r| reports.push(r.clone()))).unwrap();
        assert_eq!((summary.epochs_completed, reports.len()), (1, 1));
        let rep = &reports[0];
        assert!(
            rep.train_loss.is_finite()
                && rep.val_psnr_1step.is_some_and(f32::is_finite)
                && rep.val_det_loss.is_some_and(f32::is_finite)
                && rep.val_map50.is_some_and(f32::is_finite)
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
        let cpu_model = new_perturbed_model(nonsquare_model_cfg(w, h, 3, 2, 4), 5110 + idx as u64);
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
        let mv = |t: &Tensor| t.to_device(dev).unwrap();
        let (hv_c, _, _) = cpu_model.forward_vision_with_prior(&x_c, &prior_c).unwrap();
        let (hv_g, _, _) =
            gpu_model.forward_vision_with_prior(&mv(&x_c), &fp_to_device(&prior_c, dev, DType::F32)).unwrap();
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

    // 2. GPU ForwardPlans replay verification across all 5 inference runtimes on non-square [96, 64].
    let [w, h] = [96usize, 64usize];
    let cfg = nonsquare_model_cfg(w, h, 3, 2, 4).with_o2o_head(false);
    let base_cpu = new_perturbed_model(cfg.clone(), 5200);
    base_cpu.eval();
    with_named_params(&base_cpu, |name, p| {
        if name.contains("detect_head.cls.p3.out.bias") {
            p.copy_from(&Tensor::full(p.shape().clone(), 0.8)).unwrap();
        }
    });
    let gpu_model = clone_eval_on(&base_cpu, dev, DType::F32);
    let frames = test_frames(w as u32, h as u32, 5);
    let nms = nms_conf(0.25);

    let mut saw_right_half_box = false;
    for f in &frames[..3] {
        let gpu_dets = gpu_model.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let cpu_dets = base_cpu.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!gpu_dets.is_empty());
        assert_dets_close(&gpu_dets, &cpu_dets, 2e-2, 0.5, "gpu vs cpu 96x64");
        saw_right_half_box |= gpu_dets.iter().any(|gd| 0.5 * (gd.bbox.x1 + gd.bbox.x2) > h as f32);
    }
    assert!(saw_right_half_box && gpu_model.vision_plan_replays() >= 1);

    let o2o_gpu =
        clone_eval_on(&new_perturbed_model(nonsquare_model_cfg(w, h, 3, 2, 4), 5201), dev, DType::F32);
    for f in &frames[..3] {
        let _ = o2o_gpu.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    }
    assert!(o2o_gpu.vision_plan_replays() >= 1);

    let mut rollout = rollout_reset(clone_eval_on(&base_cpu, dev, DType::F32), &frames[..2], 1, true, 601);
    for a in disc_acts(&[0, 1, 2]) {
        assert_eq!(rollout.step(&a).unwrap().frame.dims(), &[1, 3, h, w]);
    }
    assert!(rollout.plan_replays() >= 1);

    let [pw, ph] = [64usize, 96usize];
    let p_cpu = new_perturbed_model(nonsquare_model_cfg(pw, ph, 3, 2, 4).with_o2o_head(false), 5202);
    let p_frames = test_frames(pw as u32, ph as u32, 3);
    let mut batched = batched_eng(clone_eval_on(&p_cpu, dev, DType::F32), 2, 1, true, 603);
    batched.reset_broadcast(&p_frames[..2], &[Action::Discrete(0)], Some(603)).unwrap();
    for _ in 0..3 {
        assert_eq!(
            batched.step_batch(&disc_acts(&[0, 1])).unwrap().frames.as_ref().unwrap().dims(),
            &[2, 3, ph, pw]
        );
    }
    assert!(batched.plan_replays() >= 1);

    let mut temporal = td_eng(clone_eval_on(&base_cpu, dev, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA);
    temporal.reset(&frames[0], 602).unwrap();
    for f in &frames[1..5] {
        assert!(temporal.detect_next(f, Some(&Action::Discrete(1))).unwrap().used_prior);
    }
    assert!(temporal.plan_replays() >= 1);

    let mut ac = new_ac(small_sota_ac_cfg(&cfg, 24, 1, 2, 11), 5250);
    ac.to_device(dev).unwrap();
    ac.eval();
    let mut reflex = OmniReflexRunner::new(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    reflex.set_world_prior(temporal.rollout_state().last_future.clone(), temporal.latest_memory().cloned());
    for f in &frames[..4] {
        assert!(reflex.step(&gpu_model, Some(&ac), f).unwrap().used_prior);
    }
    assert!(reflex.plan_replays() >= 1, "refusal={:?}", reflex.plan_refusal());
}
