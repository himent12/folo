//! Gradient checks, Object-Aware spatial gradient ratio verification, pseudo-saliency masks,
//! temporal frame corruption determinism, empty-GT zero-NaN safety, and config validation tests.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale, OmniTrainConfig,
    build_object_weight_map, build_pseudo_saliency_weight_map, combine_frame_boxes, corrupt_target_frames,
    corrupt_target_frames_with_boxes, corrupt_target_frames_with_boxes_in_space,
};
use folo_world::{WorldActionConfig, WorldOptimizerChoice};

use crate::tiny_arena_model_cfg;

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("out_conv.") || name.contains("spatial_proj.") || name.contains("cond_fc2.") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
        }
    }
}

#[test]
fn object_aware_flow_loss_grad_check_and_object_vs_background_ratio() {
    let b = 2usize;
    let (h, w) = (32usize, 32usize);
    let lambda_obj = 3.0f32;

    // Place a centered box covering pixels [12..20, 12..20] in normalized [0, 1] coords.
    let box_center = FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 };
    let boxes = vec![vec![box_center], vec![box_center]];
    let weight_map = build_object_weight_map(&boxes, h, w, 0.0, lambda_obj, Device::Cpu).unwrap();
    assert_eq!(weight_map.dims(), [b, 1, h, w]);

    // 1. Verify exact mean == 1.0 and exact (1 + lambda_obj) object/background weight ratio.
    let w_vals = weight_map.to_vec::<f32>().unwrap();
    let mean_w: f64 = w_vals.iter().map(|&v| v as f64).sum::<f64>() / (w_vals.len() as f64);
    assert!((mean_w - 1.0).abs() < 1e-5, "weight map mean must be 1.0, got {mean_w}");
    let bg_w = w_vals[0]; // pixel (0, 0) outside box
    let obj_w = w_vals[16 * w + 16]; // pixel (16, 16) inside box
    let ratio = obj_w / bg_w;
    assert!(
        (ratio - (1.0 + lambda_obj)).abs() < 1e-4,
        "expected object/bg weight ratio {}, got {ratio}",
        1.0 + lambda_obj
    );

    // 2. Directly verify masked object pixels receive ~(1 + lambda_obj)x gradient magnitude
    //    compared to unmasked background pixels for identical residuals.
    let target = Tensor::zeros([b, 3, h, w]);
    let pred_init = Tensor::full([b, 3, h, w], 0.5);
    let pred_leaf = pred_init.detach().requires_grad_();
    let diff = pred_leaf.sub(&target).unwrap();
    let mse = diff.square().unwrap().mul(&weight_map).unwrap().mean_all().unwrap();
    let charb = diff
        .square()
        .unwrap()
        .add_scalar(1e-4)
        .unwrap()
        .sqrt()
        .unwrap()
        .sub_scalar(1e-2)
        .unwrap()
        .mul(&weight_map)
        .unwrap()
        .mean_all()
        .unwrap();
    let loss = mse.add(&charb.mul_scalar(0.10).unwrap()).unwrap();
    let grads = loss.backward().unwrap();
    let g_vals = grads.get(&pred_leaf).unwrap().to_vec::<f32>().unwrap();
    let g_bg = g_vals[0].abs();
    let g_obj = g_vals[16 * w + 16].abs();
    assert!(g_obj > g_bg * 3.5, "object pixel grad ({g_obj}) must be ~4x background grad ({g_bg})");
    assert!(
        ((g_obj / g_bg) - (1.0 + lambda_obj)).abs() < 1e-3,
        "expected exact gradient ratio {}, got {}",
        1.0 + lambda_obj,
        g_obj / g_bg
    );

    // 3. Finite-difference grad_check of the full weighted flow loss (MSE + Charbonnier + edge).
    let mut rng = Rng::seed(101);
    let pred_rand = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let tgt_rand = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let w_small = build_object_weight_map(&[vec![box_center]], 16, 16, 2.0, lambda_obj, Device::Cpu).unwrap();
    grad_check_with(
        |xs| {
            let err = xs[0].sub(&tgt_rand)?;
            let l_mse = err.square()?.mul(&w_small)?.mean_all()?;
            let l_l1 = err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mul(&w_small)?.mean_all()?;
            let dx = err.narrow(3, 1, 15)?.sub(&err.narrow(3, 0, 15)?)?;
            let wx = w_small.narrow(3, 1, 15)?.add(&w_small.narrow(3, 0, 15)?)?.mul_scalar(0.5)?;
            let dy = err.narrow(2, 1, 15)?.sub(&err.narrow(2, 0, 15)?)?;
            let wy = w_small.narrow(2, 1, 15)?.add(&w_small.narrow(2, 0, 15)?)?.mul_scalar(0.5)?;
            let l_edge = dx
                .square()?
                .mul(&wx)?
                .mean_all()?
                .add(&dy.square()?.mul(&wy)?.mean_all()?)?
                .mul_scalar(0.5)?;
            l_mse.add(&l_l1.mul_scalar(0.10)?)?.add(&l_edge.mul_scalar(0.20)?)
        },
        std::slice::from_ref(&pred_rand),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 42 },
    )
    .unwrap();

    // 4. End-to-end OmniObjective flow-only grad check w.r.t. model's `dynamics.out_conv.weight`.
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(7)).unwrap();
    perturb_zero_inits(&model, 8);
    let obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 1.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        obj_flow_weight: 3.0,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let x1 = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let act = Tensor::from_vec(vec![2u32, 3u32], [1, 2]).unwrap();
    let cur_boxes = vec![vec![box_center]];
    let next_boxes = vec![vec![box_center]];
    let (ol, _) = obj
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&cur_boxes),
            Some(&next_boxes),
            None,
            &mut Rng::seed(99),
        )
        .unwrap();
    assert!(ol.is_finite());
    assert!(ol.flow > 0.0);
    let grads = ol.total.backward().unwrap();
    let out_w =
        model.named_parameters().into_iter().find(|(n, _)| n == "dynamics.out_conv.weight").unwrap().1;
    let gw = grads.get(&out_w).expect("grad on dynamics.out_conv.weight").to_vec::<f32>().unwrap();
    assert!(gw.iter().all(|v| v.is_finite()) && gw.iter().any(|v| v.abs() > 1e-6));
}

#[test]
fn future_consistency_and_temporal_occlusion_grad_check() {
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(true).with_iou_head(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(11)).unwrap();
    perturb_zero_inits(&model, 12);

    let obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 1.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.25,
        iou_loss_weight: 0.25,
        future_feat_weight: 0.5,
        future_det_weight: 0.5,
        temporal_corrupt_prob: 1.0,
        temporal_det_weight: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();

    let mut rng = Rng::seed(13);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![1u32, 2, 3, 4], [2, 2]).unwrap();
    let rew = Tensor::from_vec(vec![0.5f32, -0.25], [2]).unwrap();
    let done = Tensor::from_vec(vec![0u8, 1], [2]).unwrap();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.65, cy: 0.55, w: 0.25, h: 0.25 }],
    ];

    let (loss, _) = obj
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
            None,
            &mut Rng::seed(55),
        )
        .unwrap();
    assert!(loss.is_finite(), "non-finite loss: {loss:?}");
    assert!(loss.flow > 0.0);
    assert!(loss.det > 0.0);
    assert!(loss.future_feat > 0.0);
    assert!(loss.future_det > 0.0);
    assert!(loss.temporal_det > 0.0);
    assert!(loss.reward > 0.0);
    assert!(loss.done > 0.0);

    let grads = loss.total.backward().unwrap();
    let named = model.named_parameters();
    for target_name in [
        "future_adapter.proj3.conv.weight",
        "future_adapter.down4.conv.weight",
        "future_adapter.down5.conv.weight",
        "predictive_gate.p3.gamma",
        "predictive_gate.p4.gamma",
        "predictive_gate.p5.gamma",
        "detect_head.box.p3.iou_out.weight",
    ] {
        let p =
            named.iter().find(|(n, _)| n == target_name).unwrap_or_else(|| panic!("missing {target_name}"));
        let g = grads
            .get(&p.1)
            .unwrap_or_else(|| panic!("no gradient for {target_name}"))
            .to_vec::<f32>()
            .unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "non-finite grad for {target_name}");
        let min_grad = if target_name.contains("iou_out") { 1e-12 } else { 1e-7 };
        assert!(
            g.iter().any(|v| v.abs() > min_grad),
            "expected non-zero gradient on {target_name}, got max {}",
            g.iter().map(|v| v.abs()).fold(0.0f32, f32::max)
        );
    }

    // Direct finite-difference gradient check on PredictiveFusionGate::p3 (with non-zero gamma)
    // AND FuturePyramidAdapter::forward!
    let gate = model.predictive_gate.as_ref().expect("predictive_gate");
    {
        let _ng = no_grad();
        gate.p3.gamma.copy_from(&Tensor::randn(gate.p3.gamma.dims(), 0.0, 0.3, &mut rng)).unwrap();
    }
    let n3 = Tensor::randn([1, 48, 4, 4], 0.0, 0.5, &mut rng);
    let f3 = Tensor::randn([1, 48, 4, 4], 0.0, 0.5, &mut rng);
    grad_check_with(
        |xs| {
            let n_in = &xs[0];
            let f_in = &xs[1];
            let fused = gate.p3.forward(n_in, f_in).unwrap();
            fused.square()?.mean_all()
        },
        &[n3.clone(), f3.clone()],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 77 },
    )
    .unwrap();

    // Finite-difference check on FuturePyramidAdapter::forward.
    let d3 = Tensor::randn([1, 64, 4, 4], 0.0, 0.4, &mut rng);
    let cond = Tensor::randn([1, 64], 0.0, 0.4, &mut rng);
    grad_check_with(
        |xs| {
            let fp = model.future_adapter.forward(&xs[0], &xs[1]).unwrap();
            let l3 = fp.f3.square()?.mean_all()?;
            let l4 = fp.f4.square()?.mean_all()?;
            let l5 = fp.f5.square()?.mean_all()?;
            l3.add(&l4)?.add(&l5)
        },
        &[d3, cond],
        &GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 78 },
    )
    .unwrap();
}

#[test]
fn pseudo_saliency_weight_map_corrupt_determinism_and_empty_gt_safety() {
    // 1. Pseudo-saliency weight map: mean == 1.0, peak boosted ~(1 + lambda), detached.
    let mut s3_data = vec![0.0f32; 2 * 4 * 4];
    s3_data[5] = 1.0; // class 0 at (1, 1)
    let s3 = Tensor::from_vec(s3_data, [1, 2, 4, 4]).unwrap().requires_grad_();
    let w_pseudo = build_pseudo_saliency_weight_map(&s3, [32, 32], 3.0).unwrap();
    assert_eq!(w_pseudo.dims(), [1, 1, 32, 32]);
    assert!(!w_pseudo.requires_grad(), "pseudo saliency weight map must be detached");
    let vals = w_pseudo.to_vec::<f32>().unwrap();
    let mean: f64 = vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len() as f64;
    assert!((mean - 1.0).abs() < 1e-5, "mean must be 1.0, got {mean}");
    let bg = vals[0];
    let peak = vals[10 * 32 + 10]; // inside upsampled (1, 1) -> [8..16, 8..16]
    assert!(((peak / bg) - 4.0).abs() < 1e-4, "expected 4.0x saliency boost, got {}", peak / bg);

    // 2. Deterministic frame corruption & non-mutation.
    let mut rng = Rng::seed(202);
    let x1 = Tensor::randn([6, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let orig_bits: Vec<u32> = x1.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();

    let (same, did0) = corrupt_target_frames(&x1, 0.0, &mut Rng::seed(1)).unwrap();
    assert!(!did0);
    assert_eq!(same.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(), orig_bits);

    let (c_a, did_a) = corrupt_target_frames(&x1, 1.0, &mut Rng::seed(42)).unwrap();
    let (c_b, did_b) = corrupt_target_frames(&x1, 1.0, &mut Rng::seed(42)).unwrap();
    assert!(did_a && did_b);
    assert_eq!(
        c_a.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        c_b.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        "corrupt_target_frames must be bit-deterministic"
    );
    // Original x1 must be untouched!
    assert_eq!(x1.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(), orig_bits);

    // 3. Empty GT boxes in Joint & VisionOnly must never produce NaN!
    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(31)).unwrap();
    let obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 1.0,
        temporal_corrupt_prob: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let x_small = Tensor::randn([2, 3, 32, 32], 0.0, 0.3, &mut rng);
    let ctx_small = Tensor::randn([2, 6, 32, 32], 0.0, 0.3, &mut rng);
    let act_small = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let empty_boxes: Vec<Vec<FrameBox>> = vec![vec![], vec![]];

    let (joint_empty, _) = obj
        .compute_joint_step(
            &model,
            None,
            &x_small,
            &ctx_small,
            &act_small,
            None,
            None,
            Some(&empty_boxes),
            Some(&empty_boxes),
            None,
            &mut Rng::seed(32),
        )
        .unwrap();
    assert!(joint_empty.is_finite(), "empty-GT joint loss must be finite: {joint_empty:?}");
    let _g1 = joint_empty.total.backward().unwrap();

    let vis_empty = obj.compute_vision_only_step(&model, &x_small, &[]).unwrap();
    assert!(vis_empty.is_finite(), "empty-GT vision-only loss must be finite: {vis_empty:?}");
    let _g2 = vis_empty.total.backward().unwrap();

    // 4. combine_frame_boxes validation.
    let combined = combine_frame_boxes(Some(&empty_boxes), Some(&empty_boxes), 2).unwrap();
    assert_eq!(combined.len(), 2);
    assert!(combine_frame_boxes(Some(&empty_boxes), None, 3).is_err());
}

#[test]
fn objective_and_train_config_validation() {
    let ocfg = OmniObjectiveConfig::default();
    ocfg.validate().unwrap();
    let json = serde_json::to_string(&ocfg).unwrap();
    let back: OmniObjectiveConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, ocfg);

    let mut bad_obj = ocfg.clone();
    bad_obj.obj_flow_weight = -1.0;
    assert!(bad_obj.validate().is_err());

    let mut bad_prob = ocfg;
    bad_prob.temporal_corrupt_prob = 1.5;
    assert!(bad_prob.validate().is_err());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let tcfg = OmniTrainConfig::default();
    tcfg.validate(&mcfg).unwrap();
    let tjson = serde_json::to_string(&tcfg).unwrap();
    let tback: OmniTrainConfig = serde_json::from_str(&tjson).unwrap();
    assert_eq!(tback.epochs, tcfg.epochs);
    assert_eq!(tback.mode, tcfg.mode);

    let mut bad_train = tcfg;
    bad_train.self_forcing_steps = 5; // > context_len = 2
    assert!(bad_train.validate(&mcfg).is_err());
}

#[test]
fn temporal_occlusion_prior_is_causal_and_bit_identical_across_x1() {
    let mcfg = tiny_arena_model_cfg(2, 8).with_reward_done(false).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(21)).unwrap();
    perturb_zero_inits(&model, 22);

    let mut data_rng = Rng::seed(23);
    let x1_a = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let x1_b = x1_a.mul_scalar(-2.5).unwrap().add_scalar(0.7).unwrap().clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![1u32, 3, 4, 2], [2, 2]).unwrap();
    let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.3, &mut data_rng);
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
    ];

    // Check BOTH t_zero_prob = 0.0 (all t > 0, where x_t depends strongly on x1) AND t_zero_prob = 1.0
    // (exact causal fast-path reuse).
    for t_zero_prob in [0.0f32, 1.0f32] {
        let obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob,
            context_noise_prob: 0.5,
            cfg_drop_prob: 0.25,
            temporal_corrupt_prob: 0.5,
            temporal_det_weight: 0.5,
            future_feat_weight: 0.25,
            future_det_weight: 0.25,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();

        let (loss_a, _) = obj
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
                &mut Rng::seed(777),
            )
            .unwrap();
        let (loss_b, _) = obj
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
                &mut Rng::seed(777),
            )
            .unwrap();

        assert!(loss_a.is_finite() && loss_b.is_finite());
        let pa = loss_a.temporal_prior.expect("temporal_prior emitted for A");
        let pb = loss_b.temporal_prior.expect("temporal_prior emitted for B");
        for (lvl, ta, tb) in [("f3", &pa.f3, &pb.f3), ("f4", &pa.f4, &pb.f4), ("f5", &pa.f5, &pb.f5)] {
            assert!(!ta.requires_grad() && !tb.requires_grad(), "{lvl} prior must be detached");
            let ba: Vec<u32> = ta.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            let bb: Vec<u32> = tb.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(
                ba, bb,
                "t_zero_prob={t_zero_prob}: causal temporal prior {lvl} leaked x1 (not bit-identical)"
            );
        }
    }

    // Verify all-`t == 0` (`t_zero_prob = 1.0`) uses the same deterministic `z0 = 0` detached prior
    // as `t_zero_prob = 0.0` (matching known-action inference, never reusing Gaussian `z0`).
    let make_clean_obj = |t_zero_prob: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 0.5,
            temporal_det_weight: 0.5,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
    };
    let (l0, _) = make_clean_obj(0.0)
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
            &mut Rng::seed(888),
        )
        .unwrap();
    let (l1, _) = make_clean_obj(1.0)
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
            &mut Rng::seed(888),
        )
        .unwrap();
    let p0 = l0.temporal_prior.expect("p0");
    let p1 = l1.temporal_prior.expect("p1");
    assert_eq!(
        p0.f3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        p1.f3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        "t_zero_prob=1.0 must emit the same deterministic z0=0 temporal prior as t_zero_prob=0.0"
    );
}

#[test]
fn shortcut_distillation_with_teacher_and_sub_batch_fraction() {
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let student = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(41)).unwrap();
    perturb_zero_inits(&student, 42);
    let teacher = FoloOmniModel::new(mcfg, &mut Rng::seed(43)).unwrap();
    perturb_zero_inits(&teacher, 44);

    let obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        shortcut_consistency_weight: 0.5,
        shortcut_dt: 0.25,
        shortcut_batch_fraction: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();

    let mut rng = Rng::seed(45);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();

    let (ol, _) = obj
        .compute_joint_step(&student, Some(&teacher), &x1, &ctx, &act, None, None, None, None, None, &mut rng)
        .unwrap();
    assert!(ol.is_finite(), "shortcut loss must be finite: {ol:?}");
    assert!(ol.shortcut > 0.0, "expected positive shortcut distillation loss, got {}", ol.shortcut);

    let grads = ol.total.backward().unwrap();
    let s_out =
        student.named_parameters().into_iter().find(|(n, _)| n == "dynamics.out_conv.weight").unwrap().1;
    let s_grad = grads.get(&s_out).expect("student dynamics.out_conv.weight grad").to_vec::<f32>().unwrap();
    assert!(s_grad.iter().all(|v| v.is_finite()) && s_grad.iter().any(|v| v.abs() > 1e-7));

    for (name, tp) in teacher.named_parameters() {
        assert!(grads.get(&tp).is_none(), "teacher parameter `{name}` must receive zero gradients");
    }
}

#[test]
fn pseudo_saliency_non_divisible_resize_zero_dim_corrupt_and_gamma_param_group() {
    // 1. Non-divisible nearest-neighbor resize [4, 4] -> [10, 10] preserves the bottom-right corner.
    let mut s3_data = vec![0.0f32; 4 * 4];
    s3_data[3 * 4 + 3] = 1.0; // bottom-right cell (3, 3)
    let s3 = Tensor::from_vec(s3_data, [1, 1, 4, 4]).unwrap();
    let w = build_pseudo_saliency_weight_map(&s3, [10, 10], 3.0).unwrap();
    assert_eq!(w.dims(), [1, 1, 10, 10]);
    let vals = w.to_vec::<f32>().unwrap();
    let mean: f64 = vals.iter().map(|&v| v as f64).sum::<f64>() / (vals.len() as f64);
    assert!((mean - 1.0).abs() < 1e-5, "mean must be 1.0, got {mean}");
    let bg = vals[0];
    let br = vals[9 * 10 + 9];
    assert!(
        ((br / bg) - 4.0).abs() < 1e-4,
        "bottom-right corner must not be cropped on non-divisible resize: ratio={}",
        br / bg
    );

    // 2. Zero-dim guard in corrupt_target_frames.
    let z_h = Tensor::zeros([2, 3, 0, 8]);
    let (out_h, did_h) = corrupt_target_frames(&z_h, 1.0, &mut Rng::seed(1)).unwrap();
    assert!(!did_h && out_h.dims() == [2, 3, 0, 8]);
    let z_w = Tensor::zeros([2, 3, 8, 0]);
    let (out_w, did_w) = corrupt_target_frames(&z_w, 1.0, &mut Rng::seed(2)).unwrap();
    assert!(!did_w && out_w.dims() == [2, 3, 8, 0]);

    // 3. predictive_gate.*.gamma must live in `bn` (weight_decay == 0.0), never in `decay`.
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(5)).unwrap();
    for choice in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let tcfg = OmniTrainConfig { optimizer: choice, weight_decay: 1e-2, ..OmniTrainConfig::default() };
        let opt = tcfg.build_optimizer(&model).unwrap();
        let decay_grp = opt.groups().iter().find(|g| g.name == "decay").expect("decay group");
        let bn_grp = opt.groups().iter().find(|g| g.name == "bn").expect("bn group");
        assert_eq!(bn_grp.weight_decay, 0.0);
        for gamma_name in ["predictive_gate.p3.gamma", "predictive_gate.p4.gamma", "predictive_gate.p5.gamma"]
        {
            assert!(
                !decay_grp.params.iter().any(|(n, _)| n == gamma_name),
                "{choice:?}: {gamma_name} must not be in decay group"
            );
            assert!(
                bn_grp.params.iter().any(|(n, _)| n == gamma_name),
                "{choice:?}: {gamma_name} must be in no-decay bn group"
            );
        }
    }

    // 4. corrupt_target_frames_with_boxes: determinism, entity-targeted true `-1.0` blackout,
    //    and batch-size mismatch rejection.
    let bright = Tensor::full([8, 3, 32, 32], 0.8);
    let centered = vec![vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }]; 8];
    assert!(corrupt_target_frames_with_boxes(&bright, Some(&centered[..2]), 1.0, &mut Rng::seed(1)).is_err());
    let (ca, da) =
        corrupt_target_frames_with_boxes(&bright, Some(&centered), 1.0, &mut Rng::seed(77)).unwrap();
    let (cb, db) =
        corrupt_target_frames_with_boxes(&bright, Some(&centered), 1.0, &mut Rng::seed(77)).unwrap();
    assert!(da && db);
    assert_eq!(
        ca.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        cb.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>()
    );
    let vals = ca.to_vec::<f32>().unwrap();
    assert!(
        vals.iter().any(|&v| (v - (-1.0)).abs() < 1e-6),
        "entity-targeted occlusion must emit true -1.0 black pixels in [-1, 1] space"
    );
}

#[test]
fn default_eps_free_rpiou_rescues_small_boxes_and_trainer_clamps_gate_gamma() {
    use folo_vision::boxes::Xyxy;
    use folo_vision::loss::{BoxLossKind, ImageTargets, LossConfig, assign_batch};

    // 1. Default OmniObjectiveConfig enables eps_free TAL + R-PIoU + OT-DFL so small 4x4 boxes
    //    (e.g. Breakout balls & bricks at 64x64) never underflow to target_score_sum == 0.
    let ocfg = OmniObjectiveConfig::default();
    assert!(ocfg.loss_cfg.tal.eps_free, "default OmniObjectiveConfig must enable tal.eps_free");
    assert_eq!(ocfg.loss_cfg.box_loss, BoxLossKind::Rpiou);
    assert!(ocfg.loss_cfg.dfl_ot_weight > 0.0);
    assert!(ocfg.loss_cfg.tal.nwd_weight > 0.0 && ocfg.loss_cfg.nwd_weight > 0.0);

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [64, 64],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(91)).unwrap();
    let box_b = model.detect_head.levels[0].box_branch.out.bias.as_ref().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(box_b[0], 0.0);
    assert_eq!(box_b[15], -15.0);
    let img = Tensor::randn([1, 3, 64, 64], 0.0, 0.3, &mut Rng::seed(92));
    let (head, _, _) = model.forward_vision(&img).unwrap();

    // A tiny 4x4 Breakout-sized box centered at (32, 32) on 64x64.
    let tiny_target = vec![ImageTargets { boxes: vec![Xyxy::new(30.0, 30.0, 34.0, 34.0)], labels: vec![0] }];
    let legacy_asg =
        assign_batch(&head.box_raw, &head.cls_raw, &head.anchors, &tiny_target, &LossConfig::default())
            .unwrap();
    let omni_asg =
        assign_batch(&head.box_raw, &head.cls_raw, &head.anchors, &tiny_target, &ocfg.loss_cfg).unwrap();
    assert!(
        legacy_asg.target_score_sum() < 1e-6,
        "legacy eps_free=false should underflow on 4x4 boxes, got {}",
        legacy_asg.target_score_sum()
    );
    assert!(
        omni_asg.target_score_sum() > 1e-4,
        "default eps_free=true must produce positive target scores on 4x4 boxes, got {}",
        omni_asg.target_score_sum()
    );

    // 2. OmniTrainer projects predictive_gate.*.gamma into [0.0, 1.0] after every optimizer step,
    //    and Joint mode scales detect_head.* LR by head_lr_scale.
    let ds_dir = folo_test_support::TestDir::new("omni-gamma-clamp-ds");
    let train_ds = crate::make_arena_world_ds(&ds_dir, 1, 4, true, 93);
    let small_mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let small_model = FoloOmniModel::new(small_mcfg, &mut Rng::seed(94)).unwrap();
    {
        let _ng = no_grad();
        let gate = small_model.predictive_gate.as_ref().expect("gate");
        gate.p3.gamma.copy_from(&Tensor::full(gate.p3.gamma.dims(), -0.35)).unwrap();
        gate.p4.gamma.copy_from(&Tensor::full(gate.p4.gamma.dims(), 1.45)).unwrap();
    }
    let tcfg = OmniTrainConfig {
        epochs: 1,
        batch_size: 2,
        lr0: 3e-4,
        head_lr_scale: 3.0,
        warmup_epochs: 0.0,
        val_every: 0,
        seed: 95,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let opt = tcfg.build_optimizer(&small_model).unwrap();
    let head_grp = opt.groups().iter().find(|g| g.name == "decay.head").expect("decay.head group");
    assert!((head_grp.base_lr - 9e-4).abs() < 1e-12, "expected head base_lr=9e-4, got {}", head_grp.base_lr);

    let mut trainer = folo_omni::OmniTrainer::new_world(small_model, train_ds, None, tcfg, None).unwrap();
    trainer.run(None, None).unwrap();
    let gate = trainer.model().predictive_gate.as_ref().expect("gate");
    for (lvl, g) in [("p3", &gate.p3.gamma), ("p4", &gate.p4.gamma), ("p5", &gate.p5.gamma)] {
        let vals = g.to_vec::<f32>().unwrap();
        assert!(
            vals.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "predictive_gate.{lvl}.gamma must stay clamped in [0, 1], got min={} max={}",
            vals.iter().copied().fold(f32::INFINITY, f32::min),
            vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        );
    }
}

#[test]
fn corrupt_preserves_uncorrupted_and_latent_space_unbounded() {
    // Build a batch of 16 samples containing out-of-[-1, 1] values (2.5 and -3.0).
    let (b, c, h, w) = (16usize, 3usize, 8usize, 8usize);
    let sample_len = c * h * w;
    let mut raw = vec![0.0f32; b * sample_len];
    for bi in 0..b {
        for i in 0..sample_len {
            raw[bi * sample_len + i] = if (bi + i).is_multiple_of(2) { 2.5 } else { -3.0 };
        }
    }
    let x = Tensor::from_slice(&raw, [b, c, h, w]).unwrap();

    // 1. Pixel space (`pixel_space = true`, `prob = 0.5`):
    //    - Some samples receive Gaussian noise (clamped into `[-1, 1]`).
    //    - Uncorrupted samples retain exact `2.5` / `-3.0` bit-identically (never batch-wide clamped!).
    let (px_out, px_any) =
        corrupt_target_frames_with_boxes_in_space(&x, None, 0.5, true, &mut Rng::seed(1234)).unwrap();
    assert!(px_any);
    let px_vals = px_out.to_vec::<f32>().unwrap();
    let mut px_exact_uncorrupted = 0usize;
    let mut px_clamped_noised = 0usize;
    for bi in 0..b {
        let orig = &raw[bi * sample_len..(bi + 1) * sample_len];
        let got = &px_vals[bi * sample_len..(bi + 1) * sample_len];
        let exact = orig.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits());
        if exact {
            px_exact_uncorrupted += 1;
        } else if got.iter().all(|&v| (-1.0..=1.0).contains(&v))
            && got.iter().any(|&v| (v - 1.0).abs() < 1e-6 || (v + 1.0).abs() < 1e-6)
        {
            px_clamped_noised += 1;
        }
    }
    assert!(px_exact_uncorrupted > 0, "expected uncorrupted pixel-space samples preserved bit-identically");
    assert!(px_clamped_noised > 0, "expected Gaussian-noised pixel-space samples in the same batch");

    // 2. Latent space (`pixel_space = false`, `prob = 0.5`):
    //    - Uncorrupted samples are preserved bit-identically.
    //    - Noised samples remain unbounded (values outside `[-1, 1]` stay > 1.0 or < -1.0, never clamped).
    let (lat_out, lat_any) =
        corrupt_target_frames_with_boxes_in_space(&x, None, 0.5, false, &mut Rng::seed(1234)).unwrap();
    assert!(lat_any);
    let lat_vals = lat_out.to_vec::<f32>().unwrap();
    let mut lat_exact_uncorrupted = 0usize;
    let mut lat_unbounded_noised = 0usize;
    for bi in 0..b {
        let orig = &raw[bi * sample_len..(bi + 1) * sample_len];
        let got = &lat_vals[bi * sample_len..(bi + 1) * sample_len];
        let exact = orig.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits());
        if exact {
            lat_exact_uncorrupted += 1;
        } else if got.iter().any(|&v| v > 1.5) && got.iter().any(|&v| v < -1.5) {
            // Corrupted sample (noise or partial occlusion) retains out-of-[-1, 1] latent magnitudes.
            let changed_everywhere = orig.iter().zip(got).all(|(a, b)| (a - b).abs() > 1e-7);
            if changed_everywhere {
                lat_unbounded_noised += 1;
            }
        }
    }
    assert!(lat_exact_uncorrupted > 0, "expected uncorrupted latent-space samples preserved bit-identically");
    assert!(
        lat_unbounded_noised > 0,
        "expected Gaussian-noised latent-space samples to remain unbounded (not clamped to [-1, 1])"
    );

    // 3. Latent space with `prob = 1.0` on a positive tensor (`+2.0`): occlusion fills 0.0 (never -1.0)
    //    and dimming scales toward 0.0 (positive, never shifted toward -1.0).
    let pos = Tensor::full([16, c, h, w], 2.0);
    let (pos_lat, did) =
        corrupt_target_frames_with_boxes_in_space(&pos, None, 1.0, false, &mut Rng::seed(999)).unwrap();
    assert!(did);
    let pos_vals = pos_lat.to_vec::<f32>().unwrap();
    assert!(pos_vals.contains(&0.0), "latent-space occlusion must fill with 0.0");
    assert!(
        pos_vals.iter().all(|&v| v > -0.5),
        "latent-space occlusion/dimming on +2.0 must never emit -1.0 blackout or -1.0 dim shift"
    );
}
