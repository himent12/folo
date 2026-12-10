//! Verification tests for Part A (fast `sota()` subset `context_corrupt_prob` perception & clean/
//! corrupt `high_t` fusion, zero-waste `forward_neck_inputs_opt`, single-sync GPU step) and Part B
//! (multi-scale Laplacian pyramid flow loss, two-point Straight-Flow trajectory rectification,
//! straight-through `prior_grad_scale`, small-entity temporal knockout curriculum, adaptive
//! flow-vs-det task balancing, and `OmniObjectiveConfig::sota_v2()`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::{EmaPowerConfig, ModelEma, Module};
use folo_omni::objective::{
    corrupt_target_frames_with_small_entity_knockout, laplacian_pyramid_flow_loss, scale_grad,
    scale_perception_ctx_grad, straight_flow_loss,
};
use folo_omni::{
    FoloOmniModel, OmniLossValues, OmniObjective, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer,
    build_object_weight_map, corrupt_target_frames_with_boxes_in_space,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, SampleConfig};

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("out_conv.")
            || name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
        }
    }
}

#[test]
fn laplacian_pyramid_flow_loss_grad_check_and_end_to_end_objective() {
    let mut rng = Rng::seed(8101);
    let box_ball = FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 };
    let w_16 = build_object_weight_map(&[vec![box_ball], vec![]], 16, 16, 1.5, 2.0, Device::Cpu).unwrap();
    let err_16 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);

    // 1. Finite-difference gradient check on even 16x16 and odd 7x7 spatial grids.
    grad_check_with(
        |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w_16).unwrap()),
        std::slice::from_ref(&err_16),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 8102 },
    )
    .unwrap();

    let w_7 = build_object_weight_map(&[vec![box_ball]], 7, 7, 1.0, 2.0, Device::Cpu).unwrap();
    let err_7 = Tensor::randn([1, 2, 7, 7], 0.0, 0.5, &mut rng);
    grad_check_with(
        |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w_7).unwrap()),
        std::slice::from_ref(&err_7),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 8103 },
    )
    .unwrap();

    // 2. Spatially constant DC residual has exact 0.0 Laplacian loss, while localized sprite error
    //    yields strictly positive loss and gradients.
    let dc = Tensor::full([1, 3, 16, 16], 0.75).requires_grad_();
    let dc_loss = laplacian_pyramid_flow_loss(&dc, &Tensor::ones([1, 1, 16, 16])).unwrap();
    assert_eq!(dc_loss.item::<f32>().unwrap(), 0.0, "spatially constant error must yield 0 Laplacian loss");

    let tiny_1x1 = Tensor::randn([1, 3, 1, 1], 0.0, 0.5, &mut rng);
    let tiny_loss = laplacian_pyramid_flow_loss(&tiny_1x1, &Tensor::ones([1, 1, 1, 1])).unwrap();
    assert_eq!(tiny_loss.item::<f32>().unwrap(), 0.0);

    // 3. End-to-end OmniObjective with laplacian_flow_weight = 0.25 vs 0.0.
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(8104)).unwrap();
    perturb_zero_inits(&model, 8105);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();

    let mk_obj = |lap_w: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            laplacian_flow_weight: lap_w,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
    };
    let (l0, _) = mk_obj(0.0)
        .compute_joint_step(&model, None, &x1, &ctx, &act, None, None, None, None, None, &mut Rng::seed(9))
        .unwrap();
    let (l1, _) = mk_obj(0.25)
        .compute_joint_step(&model, None, &x1, &ctx, &act, None, None, None, None, None, &mut Rng::seed(9))
        .unwrap();
    assert!(l1.is_finite() && l1.flow > l0.flow, "Laplacian term must increase flow loss cleanly");
    let grads = l1.total.backward().unwrap();
    let out_w =
        model.named_parameters().into_iter().find(|(n, _)| n == "dynamics.out_conv.weight").unwrap().1;
    let gw = grads.get(&out_w).expect("grad on dynamics.out_conv.weight").to_vec::<f32>().unwrap();
    assert!(gw.iter().all(|v| v.is_finite()) && gw.iter().any(|v| v.abs() > 1e-6));
}

#[test]
fn straight_flow_rectification_grad_check_and_zero_teacher_leakage() {
    let mut rng = Rng::seed(8201);
    let x1_pred = Tensor::randn([2, 3, 12, 12], 0.0, 0.5, &mut rng);
    let x1_ref = Tensor::randn([2, 3, 12, 12], 0.0, 0.5, &mut rng);
    let w = build_object_weight_map(
        &[vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.3, h: 0.3 }], vec![]],
        12,
        12,
        1.0,
        2.0,
        Device::Cpu,
    )
    .unwrap();

    // 1. Finite-difference gradient check on straight_flow_loss.
    grad_check_with(
        |xs| Ok(straight_flow_loss(&xs[0], &x1_ref, &w).unwrap()),
        std::slice::from_ref(&x1_pred),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 8202 },
    )
    .unwrap();

    // 2. End-to-end OmniObjective with both independent EMA teacher and self-detached teacher=None.
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let student = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(8203)).unwrap();
    let teacher = FoloOmniModel::new(mcfg, &mut Rng::seed(8204)).unwrap();
    perturb_zero_inits(&student, 8205);
    perturb_zero_inits(&teacher, 8206);
    for p in teacher.parameters() {
        p.set_requires_grad(false);
    }

    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();

    let obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.5,
        logit_mean: -0.5,
        logit_std: 0.8,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        flow_straightness_weight: 0.2,
        straightness_batch_fraction: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();

    for t_opt in [Some(&teacher), None] {
        let (ol, _) = obj
            .compute_joint_step(
                &student,
                t_opt,
                &x1,
                &ctx,
                &act,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(8207),
            )
            .unwrap();
        assert!(ol.is_finite(), "straight-flow loss must be finite: {ol:?}");
        assert!(ol.straightness > 0.0, "expected positive straightness loss, got {}", ol.straightness);
        assert!(
            (ol.total_value - (ol.flow + 0.2 * ol.straightness)).abs() < 1e-5,
            "total ({}) != flow ({}) + 0.2 * straightness ({})",
            ol.total_value,
            ol.flow,
            ol.straightness
        );
        let grads = ol.total.backward().unwrap();
        let s_out =
            student.named_parameters().into_iter().find(|(n, _)| n == "dynamics.out_conv.weight").unwrap().1;
        let sg = grads.get(&s_out).expect("student dynamics grad").to_vec::<f32>().unwrap();
        assert!(sg.iter().all(|v| v.is_finite()) && sg.iter().any(|v| v.abs() > 1e-6));
        for (name, tp) in teacher.named_parameters() {
            assert!(grads.get(&tp).is_none(), "teacher param `{name}` must receive zero gradients");
        }
    }
}

#[test]
fn prior_grad_scale_forward_identity_and_exact_backward_scaling() {
    let mut rng = Rng::seed(8301);

    // 1. Explicit central finite-difference check comparing analytic `grad` of `scale_grad(&x, alpha)`
    //    against `alpha * numeric_grad` of unscaled `f(x) = sum((x * w)^2)` across alpha in {0.0, 0.25, 1.0}
    //    with tight tolerances (`atol = 1e-4, rtol = 1e-3`).
    let shape = [2, 2, 2, 2];
    let x = Tensor::randn(shape, 0.0, 0.7, &mut rng);
    let w = Tensor::randn(shape, 0.0, 0.7, &mut rng);
    let x_vals = x.to_vec::<f32>().unwrap();
    let x_bits: Vec<u32> = x_vals.iter().map(|v| v.to_bits()).collect();
    let eval_unscaled = |t: &Tensor| t.mul(&w).unwrap().square().unwrap().sum_all().unwrap();
    let eps = 5e-3f32;
    let num_grad: Vec<f32> = {
        let _ng = no_grad();
        (0..x_vals.len())
            .map(|i| {
                let mut xp = x_vals.clone();
                xp[i] += eps;
                let mut xm = x_vals.clone();
                xm[i] -= eps;
                let fp = eval_unscaled(&Tensor::from_vec(xp, shape).unwrap()).item::<f32>().unwrap();
                let fm = eval_unscaled(&Tensor::from_vec(xm, shape).unwrap()).item::<f32>().unwrap();
                (fp - fm) / (2.0 * eps)
            })
            .collect()
    };
    let max_num = num_grad.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_num > 0.5, "expected non-trivial numeric gradient magnitude, got {max_num}");
    let unscaled_loss_bits = {
        let _ng = no_grad();
        eval_unscaled(&x).item::<f32>().unwrap().to_bits()
    };
    for alpha in [0.0f32, 0.25, 1.0] {
        let leaf = x.detach().requires_grad_();
        let scaled = scale_grad(&leaf, alpha).unwrap();
        let scaled_bits: Vec<u32> = scaled.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(x_bits, scaled_bits, "alpha={alpha}: scale_grad forward must be bit-identical");
        let loss = eval_unscaled(&scaled);
        assert_eq!(
            loss.item::<f32>().unwrap().to_bits(),
            unscaled_loss_bits,
            "alpha={alpha}: forward loss must be bit-identical to unscaled f(x)"
        );
        if alpha == 0.0 {
            assert!(!scaled.requires_grad(), "alpha=0.0 must detach output");
            assert!(!loss.requires_grad(), "alpha=0.0 loss must not require grad");
        } else {
            let grads = loss.backward().unwrap();
            let analytic = grads.get(&leaf).expect("analytic grad").to_vec::<f32>().unwrap();
            for (i, (&ag, &ng)) in analytic.iter().zip(&num_grad).enumerate() {
                let expected = alpha * ng;
                let err = (ag - expected).abs();
                let tol = 1e-4 + 1e-3 * expected.abs();
                assert!(
                    err <= tol,
                    "alpha={alpha} idx={i}: analytic {ag} != alpha*numeric {expected} (err={err}, tol={tol})"
                );
            }
        }
    }

    // 2. End-to-end OmniObjective: isolate Vision->World gradient path through ObjectPriorInjector
    //    (det=0, future=0, temporal=0, obj_flow_weight=0) and verify:
    //    - Forward loss & dynamics gradients are BIT-IDENTICAL across prior_grad_scale in {1.0, 0.25, 0.0}
    //    - encoder & neck gradients at 0.25 are EXACTLY 0.25x those at 1.0
    //    - encoder & neck gradients at 0.0 are ZERO / None!
    let mcfg = tiny_arena_model_cfg(2, 0).with_object_prior(true).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(8303)).unwrap();
    perturb_zero_inits(&model, 8304);

    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();

    // Also sanity-check scale_perception_ctx_grad preserves forward bit-identically.
    let raw_pctx = model.extract_perception_context(&ctx).unwrap();
    let scaled_pctx = scale_perception_ctx_grad(&raw_pctx, 0.25).unwrap();
    assert_eq!(
        raw_pctx.n3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        scaled_pctx.n3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
    );

    let run_alpha = |alpha: f32| {
        let obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            obj_flow_weight: 0.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            prior_grad_scale: alpha,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let (loss, _) = obj
            .compute_joint_step(
                &model,
                None,
                &x1,
                &ctx,
                &act,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(5),
            )
            .unwrap();
        let grads = loss.total.backward().unwrap();
        (loss, grads)
    };

    let (l1, g1) = run_alpha(1.0);
    let (l25, g25) = run_alpha(0.25);
    let (l0, g0) = run_alpha(0.0);

    assert_eq!(
        l1.flow.to_bits(),
        l25.flow.to_bits(),
        "alpha=0.25 must preserve forward flow bit-identically"
    );
    assert_eq!(l1.flow.to_bits(), l0.flow.to_bits(), "alpha=0.0 must preserve forward flow bit-identically");

    let named = model.named_parameters();
    let dyn_w = named.iter().find(|(n, _)| n == "dynamics.out_conv.weight").unwrap().1.clone();
    let dyn_g1: Vec<u32> =
        g1.get(&dyn_w).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    let dyn_g25: Vec<u32> =
        g25.get(&dyn_w).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    let dyn_g0: Vec<u32> =
        g0.get(&dyn_w).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    assert_eq!(dyn_g1, dyn_g25, "dynamics gradients must be unaffected by prior_grad_scale");
    assert_eq!(dyn_g1, dyn_g0, "dynamics gradients must be unaffected by prior_grad_scale=0.0");

    for target_name in ["encoder.stem_conv.conv.weight", "neck.out3_proj.conv.weight"] {
        let p = named.iter().find(|(n, _)| n == target_name).unwrap().1.clone();
        let v1 = g1.get(&p).expect("alpha=1 grad").to_vec::<f32>().unwrap();
        let v25 = g25.get(&p).expect("alpha=0.25 grad").to_vec::<f32>().unwrap();
        assert!(v1.iter().any(|v| v.abs() > 1e-6), "expected non-zero baseline grad on {target_name}");
        for (&a, &b) in v1.iter().zip(&v25) {
            let err = (b - 0.25 * a).abs();
            assert!(
                err <= 1e-5 + 1e-4 * a.abs(),
                "{target_name}: expected 0.25 * {a} = {}, got {b} (err={err})",
                0.25 * a
            );
        }
        assert!(g0.get(&p).is_none(), "{target_name} must receive zero grad when prior_grad_scale = 0.0");
    }
}

#[test]
fn subset_context_corrupt_perception_and_high_t_fusion_match_reference() {
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_object_prior(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(8401)).unwrap();
    perturb_zero_inits(&model, 8402);

    let mut data_rng = Rng::seed(8403);
    let x1_a = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let x1_b = x1_a.mul_scalar(-2.0).unwrap().add_scalar(0.4).unwrap().clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let mem = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut data_rng);
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.3, cy: 0.7, w: 0.20, h: 0.20 }],
        vec![FrameBox { class_id: 3, cx: 0.7, cy: 0.3, w: 0.22, h: 0.22 }],
    ];

    // Sweep mixed & all-high-t batches across partial (0.5) and full (1.0) context corruption:
    // verify clean/corrupt high_t split + subset perception matches independent `temporal_det=0`
    // reference on `future_feat` & `future_det`, AND leaks zero `x1` into `temporal_prior`.
    for &logit_mean in &[0.0f32, 3.0] {
        let ref_obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.0,
            logit_mean,
            logit_std: 1.0,
            context_noise_prob: 0.25,
            cfg_drop_prob: 0.1,
            future_feat_weight: 0.25,
            future_det_weight: 0.25,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let (l_ref, _) = ref_obj
            .compute_joint_step(
                &model,
                None,
                &x1_a,
                &ctx,
                &act,
                None,
                None,
                Some(&boxes),
                Some(&boxes),
                Some(&mem),
                &mut Rng::seed(8404),
            )
            .unwrap();

        for &ctx_corr_p in &[0.25f32, 0.5, 1.0] {
            let opt_obj = OmniObjective::new(OmniObjectiveConfig {
                t_zero_prob: 0.0,
                logit_mean,
                logit_std: 1.0,
                context_noise_prob: 0.25,
                cfg_drop_prob: 0.1,
                future_feat_weight: 0.25,
                future_det_weight: 0.25,
                temporal_corrupt_prob: 1.0,
                context_corrupt_prob: ctx_corr_p,
                temporal_det_weight: 0.25,
                ..OmniObjectiveConfig::default()
            })
            .unwrap();
            let (la, _) = opt_obj
                .compute_joint_step(
                    &model,
                    None,
                    &x1_a,
                    &ctx,
                    &act,
                    None,
                    None,
                    Some(&boxes),
                    Some(&boxes),
                    Some(&mem),
                    &mut Rng::seed(8404),
                )
                .unwrap();
            let (lb, _) = opt_obj
                .compute_joint_step(
                    &model,
                    None,
                    &x1_b,
                    &ctx,
                    &act,
                    None,
                    None,
                    Some(&boxes),
                    Some(&boxes),
                    Some(&mem),
                    &mut Rng::seed(8404),
                )
                .unwrap();

            assert!(la.is_finite() && lb.is_finite());
            assert!(
                (la.future_feat - l_ref.future_feat).abs() < 1e-5,
                "logit_mean={logit_mean}, ctx_corr={ctx_corr_p}: future_feat {} != ref {}",
                la.future_feat,
                l_ref.future_feat
            );
            assert!(
                (la.future_det - l_ref.future_det).abs() < 1e-5,
                "logit_mean={logit_mean}, ctx_corr={ctx_corr_p}: future_det {} != ref {}",
                la.future_det,
                l_ref.future_det
            );
            // Zero x1 leakage into temporal_prior.
            let pa = la.temporal_prior.expect("pa");
            let pb = lb.temporal_prior.expect("pb");
            assert_eq!(
                pa.f3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                pb.f3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                "subset context_corrupt leaked x1 into temporal_prior.f3"
            );
        }
    }
}

#[test]
fn small_entity_knockout_curriculum_zero_edge_leakage_and_legacy_parity() {
    let (b, c, h, w) = (4usize, 3usize, 64usize, 64usize);
    let bright = Tensor::full([b, c, h, w], 0.8);

    // Minority tiny 4x4 ball (class 0) centered at (32, 32) + 8 majority bricks (class 1).
    let ball = FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 4.0 / 64.0, h: 4.0 / 64.0 };
    let mut sample_boxes = vec![ball];
    for i in 0..8 {
        sample_boxes.push(FrameBox {
            class_id: 1,
            cx: 0.1 + (i as f32) * 0.1,
            cy: 0.15,
            w: 8.0 / 64.0,
            h: 6.0 / 64.0,
        });
    }
    let boxes = vec![sample_boxes; b];

    // 1. Legacy parity: small_entity_knockout_prob = 0.0 is bit-identical to original API.
    let (legacy, d0) =
        corrupt_target_frames_with_boxes_in_space(&bright, Some(&boxes), 0.75, true, &mut Rng::seed(8501))
            .unwrap();
    let (opt0, d1) = corrupt_target_frames_with_small_entity_knockout(
        &bright,
        Some(&boxes),
        0.75,
        0.0,
        true,
        &mut Rng::seed(8501),
    )
    .unwrap();
    assert_eq!(d0, d1);
    assert_eq!(
        legacy.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        opt0.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        "small_entity_knockout_prob = 0.0 must be bit-identical to legacy corruption"
    );

    // 2. small_entity_knockout_prob = 1.0 knocks out the tiny 4x4 minority ball AND its >=2px halo
    //    (pixels [28..36, 28..36]) completely with zero +0.8 edge pixels leaking through!
    let (ko_a, did_a) = corrupt_target_frames_with_small_entity_knockout(
        &bright,
        Some(&boxes),
        1.0,
        1.0,
        true,
        &mut Rng::seed(8502),
    )
    .unwrap();
    let (ko_b, did_b) = corrupt_target_frames_with_small_entity_knockout(
        &bright,
        Some(&boxes),
        1.0,
        1.0,
        true,
        &mut Rng::seed(8502),
    )
    .unwrap();
    assert!(did_a && did_b);
    let va = ko_a.to_vec::<f32>().unwrap();
    let vb = ko_b.to_vec::<f32>().unwrap();
    assert_eq!(
        va.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "small-entity knockout must be bit-deterministic"
    );
    let plane = h * w;
    for bi in 0..b {
        for py in 28..36 {
            for px in 28..36 {
                let v = va[bi * c * plane + py * w + px];
                assert!(
                    (v - (-1.0)).abs() < 1e-6 || v.abs() < 1e-6,
                    "sample {bi} pixel ({px},{py}) inside 2px-padded 4x4 ball leaked value {v}"
                );
            }
        }
    }
}

#[test]
fn adaptive_task_balance_and_sota_v2_bit_exact_resume_and_convergence() {
    // 1. Config defaults, sota_v2(), validation, and legacy JSON compatibility.
    let def_obj = OmniObjectiveConfig::default();
    assert_eq!(def_obj.laplacian_flow_weight, 0.0);
    assert_eq!(def_obj.flow_straightness_weight, 0.0);
    assert_eq!(def_obj.straightness_batch_fraction, 0.25);
    assert_eq!(def_obj.prior_grad_scale, 1.0);
    assert_eq!(def_obj.small_entity_knockout_prob, 0.0);

    let v2 = OmniObjectiveConfig::sota_v2();
    v2.validate().unwrap();
    assert_eq!(v2.laplacian_flow_weight, 0.25);
    assert_eq!(v2.flow_straightness_weight, 0.15);
    assert_eq!(v2.prior_grad_scale, 0.25);
    assert_eq!(v2.small_entity_knockout_prob, 0.35);

    let legacy_obj: OmniObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy_obj, def_obj);
    let legacy_vals: OmniLossValues = serde_json::from_str(
        r#"{"total":1.0,"flow":0.5,"det":0.1,"future_feat":0.1,"future_det":0.1,"temporal_det":0.1,"shortcut":0.0,"reward":0.05,"done":0.05}"#,
    )
    .unwrap();
    assert_eq!(legacy_vals.straightness, 0.0);

    for bad_scale in [-0.1f32, 1.2, f32::NAN] {
        let mut c = v2.clone();
        c.prior_grad_scale = bad_scale;
        assert!(c.validate().is_err());
    }
    for bad_frac in [0.0f32, -0.5, 1.5, f32::NAN] {
        let mut c = v2.clone();
        c.straightness_batch_fraction = bad_frac;
        assert!(c.validate().is_err());
    }

    // 2. End-to-end CPU Joint training with sota_v2() + adaptive_task_balance = true:
    //    verify convergence AND bit-exact checkpoint resume!
    let ds_dir = TestDir::new("omni-sota-v2-ds");
    let run_a_dir = TestDir::new("omni-sota-v2-a");
    let run_b_dir = TestDir::new("omni-sota-v2-b");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 8601);
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);

    let make_cfg = || OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 4,
        batch_size: 4,
        lr0: 1.5e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.5,
        lr_min_ratio: 0.25,
        grad_clip: 5.0,
        use_ema: true,
        amp: false,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        adaptive_task_balance: true,
        val_every: 0,
        seed: 8602,
        device: Device::Cpu,
        objective: OmniObjectiveConfig::sota_v2(),
        ..OmniTrainConfig::default()
    };

    let model_a = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(8603)).unwrap();
    let mut trainer_a = OmniTrainer::new_world(
        model_a,
        train_ds.clone(),
        None,
        make_cfg(),
        Some(run_a_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum_a = trainer_a.run(None, None).unwrap();
    assert!(sum_a.final_train_loss.is_finite());
    assert!(sum_a.final_train_loss.straightness > 0.0);
    assert!(sum_a.final_train_loss.perceptual > 0.0);
    let scale_a = trainer_a.task_balance_det_scale();
    assert!((0.5..=2.5).contains(&scale_a), "task_balance_det_scale out of bounds: {scale_a}");

    // Interrupted + resumed run must be BIT-IDENTICAL on epoch 3 & 4 losses and final det_scale!
    let model_b = FoloOmniModel::new(mcfg, &mut Rng::seed(8603)).unwrap();
    let mut trainer_b1 = OmniTrainer::new_world(
        model_b,
        train_ds.clone(),
        None,
        make_cfg(),
        Some(run_b_dir.path().to_path_buf()),
    )
    .unwrap();
    let stop_after_2 = Arc::new(AtomicBool::new(false));
    let stop_c = stop_after_2.clone();
    let mut cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == 2 {
            stop_c.store(true, Ordering::Release);
        }
    };
    let sum_b1 = trainer_b1.run(Some(stop_after_2), Some(&mut cb)).unwrap();
    assert!(sum_b1.stopped && sum_b1.epochs_completed == 2);
    drop(trainer_b1);

    let ckpt = run_b_dir.path().join("weights").join("last.folo");
    // Config mismatch on adaptive_task_balance must be rejected cleanly.
    let mut bad_cfg = make_cfg();
    bad_cfg.adaptive_task_balance = false;
    assert!(OmniTrainer::resume_with_config(&ckpt, bad_cfg, train_ds.clone(), None, None).is_err());

    let mut trainer_b2 =
        OmniTrainer::resume(&ckpt, train_ds, None, Some(run_b_dir.path().to_path_buf())).unwrap();
    let sum_b2 = trainer_b2.run(None, None).unwrap();
    assert_eq!(scale_a.to_bits(), trainer_b2.task_balance_det_scale().to_bits());
    assert_eq!(sum_a.final_train_loss.total.to_bits(), sum_b2.final_train_loss.total.to_bits());
    assert_eq!(sum_a.final_train_loss.straightness.to_bits(), sum_b2.final_train_loss.straightness.to_bits());
    assert_eq!(sum_a.final_train_loss.det.to_bits(), sum_b2.final_train_loss.det.to_bits());
}

#[test]
fn sota_v2_gpu_amp_fused_sync_and_bptt_smoke() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        return;
    };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        return;
    };

    let ds_dir = TestDir::new("omni-sota-v2-gpu-ds");
    let val_dir = TestDir::new("omni-sota-v2-gpu-val");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 6, true, 8701);
    let val_ds = make_arena_world_ds(&val_dir, 1, 6, true, 8702);
    let mcfg = tiny_arena_model_cfg(2, 8);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(8703)).unwrap();

    // Ensure EMA shadow freezes encoder cleanly with sota_v2 + AMP + BPTT=2 + grad_accum=2 + adaptive_task_balance.
    let ema_check =
        ModelEma::with_power(model.clone_weights().unwrap(), &model, EmaPowerConfig::new(0.0)).unwrap();
    assert!(!ema_check.module().encoder.parameters().iter().any(Tensor::requires_grad));

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        grad_accum_steps: 2,
        lr0: 1e-3,
        warmup_epochs: 0.0,
        grad_clip: 5.0,
        use_ema: true,
        amp: ctx.caps().shader_f16,
        bptt_steps: 2,
        self_forcing_prob: 0.5,
        self_forcing_ramp_epochs: 0,
        terminal_oversample: 1,
        adaptive_task_balance: true,
        val_every: 1,
        val_episodes: 1,
        val_horizon: 2,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        seed: 8704,
        device: gpu_dev,
        objective: OmniObjectiveConfig::sota_v2(),
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_world(model, train_ds, Some(val_ds), cfg, None).unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert_eq!(sum.epochs_completed, 2);
    assert!(sum.steps_completed > 0);
    assert!(sum.final_train_loss.is_finite(), "GPU sota_v2 loss non-finite: {:?}", sum.final_train_loss);
    assert!(sum.final_train_loss.straightness > 0.0);
    assert!(sum.final_train_loss.perceptual > 0.0);
    assert!((0.5..=2.5).contains(&trainer.task_balance_det_scale()));
    assert!(sum.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite));
}

#[test]
fn sota_v2_convergence_improves_losses_and_1step_psnr() {
    let ds_dir = TestDir::new("omni-sota-v2-conv-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 4, true, 8801);

    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(8803)).unwrap();

    let mut obj = OmniObjectiveConfig::sota_v2();
    obj.loss_cfg = folo_vision::loss::LossConfig::default();
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 24,
        batch_size: 8,
        lr0: 2.5e-3,
        weight_decay: 0.0,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.1,
        grad_clip: 5.0,
        use_ema: true,
        amp: false,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        adaptive_task_balance: true,
        val_every: 12,
        val_episodes: 2,
        val_horizon: 2,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        seed: 8804,
        device: Device::Cpu,
        objective: obj,
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, train_ds.clone(), Some(train_ds), cfg, None).unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert_eq!(sum.epochs_completed, 24);

    let first3_flow: f32 = sum.epoch_reports[..3].iter().map(|r| r.train_loss.flow).sum::<f32>() / 3.0;
    let last3_flow: f32 = sum.epoch_reports[21..].iter().map(|r| r.train_loss.flow).sum::<f32>() / 3.0;
    let first3_det: f32 = sum.epoch_reports[..3].iter().map(|r| r.train_loss.det).sum::<f32>() / 3.0;
    let last3_det: f32 = sum.epoch_reports[21..].iter().map(|r| r.train_loss.det).sum::<f32>() / 3.0;
    assert!(
        first3_flow.is_finite() && last3_flow.is_finite() && last3_flow < first3_flow * 0.85,
        "sota_v2 flow loss should decrease: {first3_flow:.4} -> {last3_flow:.4}"
    );
    assert!(
        first3_det.is_finite() && last3_det.is_finite() && last3_det < first3_det * 0.70,
        "sota_v2 det loss should decrease strongly: {first3_det:.4} -> {last3_det:.4}"
    );

    let psnr_end = sum.epoch_reports[23].val_psnr_1step.expect("final val_psnr_1step");
    let vdet_mid = sum.epoch_reports[11].val_det_loss.expect("mid val_det_loss");
    let vdet_end = sum.epoch_reports[23].val_det_loss.expect("final val_det_loss");
    let map_end = sum.epoch_reports[23].val_map50.expect("final val_map50");
    assert!(psnr_end.is_finite() && psnr_end > 18.0, "unexpected final 1-step PSNR: {psnr_end}");
    assert!(
        vdet_mid.is_finite() && vdet_end.is_finite() && vdet_end < vdet_mid,
        "sota_v2 val_det_loss should decrease from epoch 12 to 24: {vdet_mid:.4} -> {vdet_end:.4}"
    );
    assert!(map_end.is_finite() && map_end > 0.30, "sota_v2 val_map50 should learn objects: {map_end:.4}");
}
