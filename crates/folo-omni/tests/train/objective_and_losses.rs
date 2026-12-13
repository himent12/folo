//! Objective loss math, finite-difference `grad_check`, frame corruption, weight-map invariants,
//! and config validation tests.

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_omni::objective::{
    corrupt_target_frames_with_small_entity_knockout, laplacian_pyramid_flow_loss, straight_flow_loss,
};
use folo_omni::{
    FoloOmniModel, FuturePyramid, OmniLossValues, OmniModelConfig, OmniNeckFeatures, OmniObjective,
    OmniObjectiveConfig, OmniScale, OmniTrainConfig, build_motion_salience_map, build_object_weight_map,
    build_pseudo_saliency_weight_map, combine_frame_boxes, combine_object_and_motion_weight_map,
    corrupt_target_frames, corrupt_target_frames_with_boxes, corrupt_target_frames_with_boxes_in_space,
    jepa_future_feat_loss,
};
use folo_world::{WorldActionConfig, WorldOptimizerChoice};

use crate::common::assert_bits_eq;
use crate::{find_param, freeze_model, perturb_zero_inits, tiny_arena_model_cfg};

fn mk_box(class_id: u32, cx: f32, cy: f32, w: f32, h: f32) -> FrameBox {
    FrameBox { class_id, cx, cy, w, h }
}

fn assert_grad_nonzero(grads: &folo_core::Grads, p: &Tensor, min_abs: f32, label: &str) {
    let g = grads.get(p).unwrap_or_else(|| panic!("missing grad on {label}")).to_vec::<f32>().unwrap();
    assert!(g.iter().all(|v| v.is_finite()), "non-finite grad on {label}");
    assert!(g.iter().any(|v| v.abs() > min_abs), "zero grad on {label}");
}

#[test]
fn flow_motion_laplacian_straight_and_jepa_grad_checks_and_invariants() {
    let mut rng = Rng::seed(101);
    let center = mk_box(0, 0.5, 0.5, 0.25, 0.25);

    // 1. Object-aware weight map: mean == 1.0, exact (1 + lambda_obj) ratio & grad ratio.
    let w_obj =
        build_object_weight_map(&[vec![center], vec![center]], 32, 32, 0.0, 3.0, Device::Cpu).unwrap();
    assert_eq!(w_obj.dims(), [2, 1, 32, 32]);
    let wv = w_obj.to_vec::<f32>().unwrap();
    assert!((wv.iter().map(|&v| v as f64).sum::<f64>() / wv.len() as f64 - 1.0).abs() < 1e-5);
    assert!(((wv[16 * 32 + 16] / wv[0]) - 4.0).abs() < 1e-4);

    let pred_leaf = Tensor::full([2, 3, 32, 32], 0.5).detach().requires_grad_();
    let diff = pred_leaf.sub(&Tensor::zeros([2, 3, 32, 32])).unwrap();
    let mse = diff.square().unwrap().mul(&w_obj).unwrap().mean_all().unwrap();
    let charb = diff
        .square()
        .unwrap()
        .add_scalar(1e-4)
        .unwrap()
        .sqrt()
        .unwrap()
        .sub_scalar(1e-2)
        .unwrap()
        .mul(&w_obj)
        .unwrap()
        .mean_all()
        .unwrap();
    let gv = mse
        .add(&charb.mul_scalar(0.10).unwrap())
        .unwrap()
        .backward()
        .unwrap()
        .get(&pred_leaf)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(((gv[16 * 32 + 16].abs() / gv[0].abs()) - 4.0).abs() < 1e-3);

    // 2. Motion salience + combine_object_and_motion_weight_map invariants & edge cases.
    let zero_f = Tensor::zeros([2, 3, 32, 32]);
    let sal_static = build_motion_salience_map(&zero_f, &zero_f).unwrap();
    assert!(!sal_static.requires_grad() && sal_static.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
    let mut x1_buf = vec![0.0f32; 2 * 3 * 32 * 32];
    for ch in 0..3 {
        for py in 12..16 {
            for px in 12..16 {
                x1_buf[ch * 1024 + py * 32 + px] = 1.0;
            }
        }
    }
    let sal = build_motion_salience_map(&Tensor::from_vec(x1_buf, [2, 3, 32, 32]).unwrap(), &zero_f).unwrap();
    let sv = sal.to_vec::<f32>().unwrap();
    assert_eq!(sv[0], 0.0);
    assert!((sv[14 * 32 + 14] - 1.0).abs() < 1e-5);
    let w_joint = combine_object_and_motion_weight_map(&w_obj, &sal, 2.0).unwrap();
    let jv = w_joint.to_vec::<f32>().unwrap();
    assert!(
        !w_joint.requires_grad()
            && (jv.iter().map(|&v| v as f64).sum::<f64>() / jv.len() as f64 - 1.0).abs() < 1e-5
    );
    assert!(jv[14 * 32 + 14] > jv[0] * 2.0);

    // Edge cases: zero-dim reject, F16 zero-weight detached F32, 1e37 overflow-free, all-zero -> 1.0, NaN propagates.
    assert!(
        combine_object_and_motion_weight_map(&Tensor::zeros([0, 1, 4, 4]), &Tensor::zeros([0, 1, 4, 4]), 1.0)
            .is_err()
    );
    let f16_base = Tensor::ones([1, 1, 4, 4]).to_dtype(DType::F16).unwrap().requires_grad_();
    let out0 = combine_object_and_motion_weight_map(&f16_base, &Tensor::zeros([1, 1, 4, 4]), 0.0).unwrap();
    assert_eq!(out0.dtype(), DType::F32);
    assert!(!out0.requires_grad());
    let mut spike = vec![0.0f32; 16];
    spike[5] = 1.0;
    let out_huge = combine_object_and_motion_weight_map(
        &Tensor::ones([1, 1, 4, 4]),
        &Tensor::from_vec(spike, [1, 1, 4, 4]).unwrap(),
        1e37,
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    assert!(out_huge.iter().all(|v| v.is_finite()) && (out_huge[5] - 16.0).abs() < 1e-4);
    let out_z =
        combine_object_and_motion_weight_map(&Tensor::zeros([1, 1, 4, 4]), &Tensor::zeros([1, 1, 4, 4]), 2.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
    assert!(out_z.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    let out_nan = combine_object_and_motion_weight_map(
        &Tensor::full([1, 1, 4, 4], f32::NAN),
        &Tensor::zeros([1, 1, 4, 4]),
        2.0,
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    assert!(out_nan.iter().any(|v| v.is_nan()));

    // 3. Pseudo-saliency (divisible + non-divisible [4,4] -> [10,10]).
    let mut s3_data = vec![0.0f32; 2 * 16];
    s3_data[5] = 1.0;
    let w_ps = build_pseudo_saliency_weight_map(
        &Tensor::from_vec(s3_data, [1, 2, 4, 4]).unwrap().requires_grad_(),
        [32, 32],
        3.0,
    )
    .unwrap();
    assert!(!w_ps.requires_grad());
    let psv = w_ps.to_vec::<f32>().unwrap();
    assert!(((psv[10 * 32 + 10] / psv[0]) - 4.0).abs() < 1e-4);
    let mut br_data = vec![0.0f32; 16];
    br_data[15] = 1.0;
    let w_nd =
        build_pseudo_saliency_weight_map(&Tensor::from_vec(br_data, [1, 1, 4, 4]).unwrap(), [10, 10], 3.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
    assert!(((w_nd[99] / w_nd[0]) - 4.0).abs() < 1e-4);

    // 4. Finite-difference grad checks: weighted flow + edge, Laplacian (16x16 & 7x7), straight-flow, JEPA cosine.
    let gc = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 42 };
    let pred16 = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let tgt16 = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let w16 = build_object_weight_map(&[vec![center]], 16, 16, 2.0, 3.0, Device::Cpu).unwrap();
    grad_check_with(
        |xs| {
            let err = xs[0].sub(&tgt16)?;
            let mse = err.square()?.mul(&w16)?.mean_all()?;
            let l1 = err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mul(&w16)?.mean_all()?;
            let dx = err.narrow(3, 1, 15)?.sub(&err.narrow(3, 0, 15)?)?;
            let wx = w16.narrow(3, 1, 15)?.add(&w16.narrow(3, 0, 15)?)?.mul_scalar(0.5)?;
            let dy = err.narrow(2, 1, 15)?.sub(&err.narrow(2, 0, 15)?)?;
            let wy = w16.narrow(2, 1, 15)?.add(&w16.narrow(2, 0, 15)?)?.mul_scalar(0.5)?;
            let edge = dx
                .square()?
                .mul(&wx)?
                .mean_all()?
                .add(&dy.square()?.mul(&wy)?.mean_all()?)?
                .mul_scalar(0.5)?;
            mse.add(&l1.mul_scalar(0.10)?)?.add(&edge.mul_scalar(0.20)?)
        },
        std::slice::from_ref(&pred16),
        &gc,
    )
    .unwrap();

    grad_check_with(
        |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w16).unwrap()),
        std::slice::from_ref(&pred16),
        &gc,
    )
    .unwrap();
    let err7 = Tensor::randn([1, 2, 7, 7], 0.0, 0.5, &mut rng);
    let w7 = build_object_weight_map(&[vec![center]], 7, 7, 1.0, 2.0, Device::Cpu).unwrap();
    grad_check_with(
        |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w7).unwrap()),
        std::slice::from_ref(&err7),
        &gc,
    )
    .unwrap();
    assert_eq!(
        laplacian_pyramid_flow_loss(&Tensor::full([1, 3, 16, 16], 0.75), &Tensor::ones([1, 1, 16, 16]))
            .unwrap()
            .item::<f32>()
            .unwrap(),
        0.0
    );
    assert_eq!(
        laplacian_pyramid_flow_loss(
            &Tensor::randn([1, 3, 1, 1], 0.0, 0.5, &mut rng),
            &Tensor::ones([1, 1, 1, 1])
        )
        .unwrap()
        .item::<f32>()
        .unwrap(),
        0.0
    );

    grad_check_with(
        |xs| Ok(straight_flow_loss(&xs[0], &tgt16, &w16).unwrap()),
        std::slice::from_ref(&pred16),
        &gc,
    )
    .unwrap();

    let (f3, f4, f5) = (
        Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng),
    );
    let jepa_tgt = OmniNeckFeatures {
        n3: Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng),
        n4: Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng),
        n5: Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng),
    };
    let w4d = Tensor::from_slice(&[0.5f32, 0.9], [2, 1, 1, 1]).unwrap();
    grad_check_with(
        |xs| {
            Ok(jepa_future_feat_loss(
                &FuturePyramid { f3: xs[0].clone(), f4: xs[1].clone(), f5: xs[2].clone() },
                &jepa_tgt,
                &w4d,
                0.5,
            )
            .unwrap())
        },
        &[f3.clone(), f4.clone(), f5.clone()],
        &gc,
    )
    .unwrap();

    // JEPA identical zero/near-zero safety + F16 autocast safety.
    for scale in [1.0f32, 1e-3, 0.0] {
        let (l3, l4, l5) = (
            f3.mul_scalar(scale).unwrap().detach().requires_grad_(),
            f4.mul_scalar(scale).unwrap().detach().requires_grad_(),
            f5.mul_scalar(scale).unwrap().detach().requires_grad_(),
        );
        let loss = jepa_future_feat_loss(
            &FuturePyramid { f3: l3.clone(), f4: l4.clone(), f5: l5.clone() },
            &OmniNeckFeatures { n3: l3.detach(), n4: l4.detach(), n5: l5.detach() },
            &w4d,
            0.75,
        )
        .unwrap();
        assert_eq!(loss.item::<f32>().unwrap(), 0.0);
        let gs = loss.backward().unwrap();
        for leaf in [&l3, &l4, &l5] {
            assert!(gs.get(leaf).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
        }
    }
    let (lf3, lf4, lf5) =
        (f3.detach().requires_grad_(), f4.detach().requires_grad_(), f5.detach().requires_grad_());
    let f16_tgt = OmniNeckFeatures {
        n3: jepa_tgt.n3.to_dtype(DType::F16).unwrap(),
        n4: jepa_tgt.n4.to_dtype(DType::F16).unwrap(),
        n5: jepa_tgt.n5.to_dtype(DType::F16).unwrap(),
    };
    let f16_loss = {
        let _amp = autocast();
        jepa_future_feat_loss(
            &FuturePyramid {
                f3: lf3.to_dtype(DType::F16).unwrap(),
                f4: lf4.to_dtype(DType::F16).unwrap(),
                f5: lf5.to_dtype(DType::F16).unwrap(),
            },
            &f16_tgt,
            &w4d.to_dtype(DType::F16).unwrap(),
            0.5,
        )
        .unwrap()
    };
    assert_eq!(f16_loss.dtype(), DType::F32);
    assert!(f16_loss.item::<f32>().unwrap().is_finite());
    let f16_gs = f16_loss.backward().unwrap();
    for leaf in [&lf3, &lf4, &lf5] {
        assert!(f16_gs.get(leaf).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn joint_step_gate_adapter_grad_checks_shortcut_straight_laplacian_and_jepa_ema() {
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(true).with_iou_head(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(11)).unwrap();
    perturb_zero_inits(&model, 12);
    let teacher = FoloOmniModel::new(mcfg, &mut Rng::seed(13)).unwrap();
    perturb_zero_inits(&teacher, 14);
    freeze_model(&teacher);

    let mut rng = Rng::seed(15);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![1u32, 2, 3, 4], [2, 2]).unwrap();
    let rew = Tensor::from_vec(vec![0.5f32, -0.25], [2]).unwrap();
    let done = Tensor::from_vec(vec![0u8, 1], [2]).unwrap();
    let boxes = vec![vec![mk_box(0, 0.4, 0.4, 0.25, 0.25)], vec![mk_box(2, 0.65, 0.55, 0.25, 0.25)]];

    // 1. Full Joint step: all terms finite & positive + grads on future_adapter, predictive_gate, iou_out.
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
        laplacian_flow_weight: 0.25,
        shortcut_consistency_weight: 0.5,
        shortcut_dt: 0.25,
        shortcut_batch_fraction: 0.5,
        flow_straightness_weight: 0.2,
        straightness_batch_fraction: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let (loss, _) = obj
        .compute_joint_step(
            &model,
            Some(&teacher),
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
    assert!(
        loss.is_finite()
            && loss.flow > 0.0
            && loss.det > 0.0
            && loss.future_feat > 0.0
            && loss.future_det > 0.0
            && loss.temporal_det > 0.0
            && loss.reward > 0.0
            && loss.done > 0.0
            && loss.shortcut > 0.0
            && loss.straightness > 0.0
    );
    let grads = loss.total.backward().unwrap();
    for (name, min_g) in [
        ("future_adapter.proj3.conv.weight", 1e-7),
        ("future_adapter.down4.conv.weight", 1e-7),
        ("future_adapter.down5.conv.weight", 1e-7),
        ("predictive_gate.p3.gamma", 1e-7),
        ("predictive_gate.p4.gamma", 1e-7),
        ("predictive_gate.p5.gamma", 1e-7),
        ("detect_head.box.p3.iou_out.weight", 1e-12),
        ("dynamics.out_conv.weight", 1e-7),
    ] {
        assert_grad_nonzero(&grads, &find_param(&model, name), min_g, name);
    }
    for (name, tp) in teacher.named_parameters() {
        assert!(grads.get(&tp).is_none(), "teacher param `{name}` must receive zero gradients");
    }

    // 2. Direct finite-difference grad checks on PredictiveFusionGate::p3 and FuturePyramidAdapter::forward.
    let gate = model.predictive_gate.as_ref().unwrap();
    {
        let _ng = no_grad();
        gate.p3.gamma.copy_from(&Tensor::randn(gate.p3.gamma.dims(), 0.0, 0.3, &mut rng)).unwrap();
    }
    let gc = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 77 };
    let (n3, f3) =
        (Tensor::randn([1, 48, 4, 4], 0.0, 0.5, &mut rng), Tensor::randn([1, 48, 4, 4], 0.0, 0.5, &mut rng));
    grad_check_with(|xs| gate.p3.forward(&xs[0], &xs[1]).unwrap().square()?.mean_all(), &[n3, f3], &gc)
        .unwrap();
    let (d3, cond) =
        (Tensor::randn([1, 64, 4, 4], 0.0, 0.4, &mut rng), Tensor::randn([1, 64], 0.0, 0.4, &mut rng));
    grad_check_with(
        |xs| {
            let fp = model.future_adapter.forward(&xs[0], &xs[1]).unwrap();
            fp.f3.square()?.mean_all()?.add(&fp.f4.square()?.mean_all()?)?.add(&fp.f5.square()?.mean_all()?)
        },
        &[d3, cond],
        &gc,
    )
    .unwrap();

    // 3. V-JEPA EMA teacher target vs student target & perceptual teacher encoder reuse + sota() smoke.
    let run_ss = |jepa_ema: bool, perc_w: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            future_feat_weight: 0.5,
            jepa_cosine_weight: 0.5,
            jepa_use_ema_target: jepa_ema,
            perceptual_loss_weight: perc_w,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
        .compute_world_self_supervised_step(
            &model,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            &mut Rng::seed(77),
        )
        .unwrap()
        .0
    };
    let (l_stu, l_ema, l_reuse) = (run_ss(false, 0.0), run_ss(true, 0.0), run_ss(true, 0.1));
    assert!((l_stu.future_feat - l_ema.future_feat).abs() > 1e-5);
    assert!((l_ema.future_feat - l_reuse.future_feat).abs() < 1e-6 && l_reuse.perceptual > 0.0);

    let sota = OmniObjective::new(OmniObjectiveConfig::sota()).unwrap();
    let (jl, _) = sota
        .compute_joint_step(
            &model,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            None,
            &mut Rng::seed(78),
        )
        .unwrap();
    let (sl, _) = sota
        .compute_world_self_supervised_step(
            &model,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            &mut Rng::seed(79),
        )
        .unwrap();
    assert!(jl.is_finite() && jl.perceptual > 0.0 && sl.is_finite() && sl.future_feat > 0.0);

    // 4. Empty GT boxes zero-NaN safety & combine_frame_boxes.
    let empty: Vec<Vec<FrameBox>> = vec![vec![], vec![]];
    let (je, _) = obj
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&empty),
            Some(&empty),
            None,
            &mut Rng::seed(80),
        )
        .unwrap();
    assert!(je.is_finite());
    let _ = je.total.backward().unwrap();
    let ve = obj.compute_vision_only_step(&model, &x1, &[]).unwrap();
    assert!(ve.is_finite());
    let _ = ve.total.backward().unwrap();
    assert_eq!(combine_frame_boxes(Some(&empty), Some(&empty), 2).unwrap().len(), 2);
    assert!(combine_frame_boxes(Some(&empty), None, 3).is_err());
}

#[test]
fn corruption_knockout_eps_free_small_box_and_config_validation() {
    use folo_vision::boxes::Xyxy;
    use folo_vision::loss::{BoxLossKind, ImageTargets, LossConfig, assign_batch};

    // 1. Frame corruption determinism, non-mutation, zero-dim guard, pixel vs latent unboundedness,
    //    and small-entity knockout with zero edge leakage.
    let x1 = Tensor::randn([6, 3, 32, 32], 0.0, 0.5, &mut Rng::seed(202)).clamp(-1.0, 1.0).unwrap();
    let (same, d0) = corrupt_target_frames(&x1, 0.0, &mut Rng::seed(1)).unwrap();
    assert!(!d0);
    assert_bits_eq(&x1, &same, "prob=0");
    let (ca, da) = corrupt_target_frames(&x1, 1.0, &mut Rng::seed(42)).unwrap();
    let (cb, db) = corrupt_target_frames(&x1, 1.0, &mut Rng::seed(42)).unwrap();
    assert!(da && db);
    assert_bits_eq(&ca, &cb, "corrupt deterministic");
    assert!(!corrupt_target_frames(&Tensor::zeros([2, 3, 0, 8]), 1.0, &mut Rng::seed(1)).unwrap().1);
    assert!(!corrupt_target_frames(&Tensor::zeros([2, 3, 8, 0]), 1.0, &mut Rng::seed(2)).unwrap().1);

    let bright = Tensor::full([4, 3, 64, 64], 0.8);
    let ball = mk_box(0, 0.5, 0.5, 4.0 / 64.0, 4.0 / 64.0);
    let mut sb = vec![ball];
    for i in 0..8 {
        sb.push(mk_box(1, 0.1 + i as f32 * 0.1, 0.15, 8.0 / 64.0, 6.0 / 64.0));
    }
    let boxes = vec![sb; 4];
    assert!(corrupt_target_frames_with_boxes(&bright, Some(&boxes[..2]), 1.0, &mut Rng::seed(1)).is_err());
    let (leg, ld) =
        corrupt_target_frames_with_boxes_in_space(&bright, Some(&boxes), 0.75, true, &mut Rng::seed(8501))
            .unwrap();
    let (k0, kd) = corrupt_target_frames_with_small_entity_knockout(
        &bright,
        Some(&boxes),
        0.75,
        0.0,
        true,
        &mut Rng::seed(8501),
    )
    .unwrap();
    assert_eq!(ld, kd);
    assert_bits_eq(&leg, &k0, "knockout=0 matches legacy");
    let (ko, kdid) = corrupt_target_frames_with_small_entity_knockout(
        &bright,
        Some(&boxes),
        1.0,
        1.0,
        true,
        &mut Rng::seed(8502),
    )
    .unwrap();
    assert!(kdid);
    let kov = ko.to_vec::<f32>().unwrap();
    for bi in 0..4 {
        for py in 28..36 {
            for px in 28..36 {
                let v = kov[bi * 3 * 4096 + py * 64 + px];
                assert!((v + 1.0).abs() < 1e-6 || v.abs() < 1e-6, "ball halo leaked {v}");
            }
        }
    }

    // Out-of-[-1,1] tensor: uncorrupted lanes stay bit-exact; pixel noise clamps to [-1,1], latent stays unbounded.
    let sl = 3 * 8 * 8;
    let raw: Vec<f32> = (0..16 * sl).map(|i| if i % 2 == 0 { 2.5 } else { -3.0 }).collect();
    let x_big = Tensor::from_slice(&raw, [16, 3, 8, 8]).unwrap();
    let px_v = corrupt_target_frames_with_boxes_in_space(&x_big, None, 0.5, true, &mut Rng::seed(1234))
        .unwrap()
        .0
        .to_vec::<f32>()
        .unwrap();
    let lat_v = corrupt_target_frames_with_boxes_in_space(&x_big, None, 0.5, false, &mut Rng::seed(1234))
        .unwrap()
        .0
        .to_vec::<f32>()
        .unwrap();
    assert!((0..16).any(|bi| {
        raw[bi * sl..(bi + 1) * sl]
            .iter()
            .zip(&px_v[bi * sl..(bi + 1) * sl])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }));
    assert!((0..16).any(|bi| px_v[bi * sl..(bi + 1) * sl].iter().all(|&v| (-1.0..=1.0).contains(&v))));
    assert!((0..16).any(|bi| {
        lat_v[bi * sl..(bi + 1) * sl].iter().any(|&v| v > 1.5)
            && raw[bi * sl..(bi + 1) * sl]
                .iter()
                .zip(&lat_v[bi * sl..(bi + 1) * sl])
                .all(|(a, b)| (a - b).abs() > 1e-7)
    }));
    let pos_lat = corrupt_target_frames_with_boxes_in_space(
        &Tensor::full([16, 3, 8, 8], 2.0),
        None,
        1.0,
        false,
        &mut Rng::seed(999),
    )
    .unwrap()
    .0
    .to_vec::<f32>()
    .unwrap();
    assert!(pos_lat.contains(&0.0) && pos_lat.iter().all(|&v| v > -0.5));

    // 2. Default eps_free + R-PIoU rescues tiny 4x4 boxes on 64x64 + gamma param group no-decay.
    let ocfg = OmniObjectiveConfig::default();
    assert!(
        ocfg.loss_cfg.tal.eps_free
            && ocfg.loss_cfg.box_loss == BoxLossKind::Rpiou
            && ocfg.loss_cfg.dfl_ot_weight > 0.0
    );
    let m64 = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [64, 64],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_predictive_fusion(true),
        &mut Rng::seed(91),
    )
    .unwrap();
    let (head, _, _) =
        m64.forward_vision(&Tensor::randn([1, 3, 64, 64], 0.0, 0.3, &mut Rng::seed(92))).unwrap();
    let tiny_gt = vec![ImageTargets { boxes: vec![Xyxy::new(30.0, 30.0, 34.0, 34.0)], labels: vec![0] }];
    assert!(
        assign_batch(&head.box_raw, &head.cls_raw, &head.anchors, &tiny_gt, &LossConfig::default())
            .unwrap()
            .target_score_sum()
            < 1e-6
    );
    assert!(
        assign_batch(&head.box_raw, &head.cls_raw, &head.anchors, &tiny_gt, &ocfg.loss_cfg)
            .unwrap()
            .target_score_sum()
            > 1e-4
    );

    // 3. Config validation & legacy JSON backward compatibility.
    ocfg.validate().unwrap();
    let v2 = OmniObjectiveConfig::sota_v2();
    v2.validate().unwrap();
    assert_eq!(serde_json::from_str::<OmniObjectiveConfig>("{}").unwrap(), ocfg);
    let legacy_vals: OmniLossValues = serde_json::from_str(
        r#"{"total":1.0,"flow":0.5,"det":0.1,"future_feat":0.1,"future_det":0.1,"temporal_det":0.1,"shortcut":0.0,"reward":0.05,"done":0.05}"#,
    )
    .unwrap();
    assert_eq!(legacy_vals.perceptual, 0.0);
    assert_eq!(legacy_vals.straightness, 0.0);

    for bad in [
        OmniObjectiveConfig { obj_flow_weight: -1.0, ..ocfg.clone() },
        OmniObjectiveConfig { temporal_corrupt_prob: 1.5, ..ocfg.clone() },
        OmniObjectiveConfig { perceptual_loss_weight: -0.1, ..ocfg.clone() },
        OmniObjectiveConfig { perceptual_loss_weight: f32::NAN, ..ocfg.clone() },
        OmniObjectiveConfig { prior_grad_scale: 1.2, ..v2.clone() },
        OmniObjectiveConfig { straightness_batch_fraction: 0.0, ..v2 },
    ] {
        assert!(bad.validate().is_err());
    }

    let mcfg = tiny_arena_model_cfg(2, 8);
    let tdef = OmniTrainConfig::default();
    tdef.validate(&mcfg).unwrap();
    assert_eq!(serde_json::from_str::<OmniTrainConfig>("{}").unwrap().rare_class_oversample, 1);
    assert!(OmniTrainConfig { self_forcing_steps: 5, ..tdef.clone() }.validate(&mcfg).is_err());
    for bad_os in [0usize, 17, usize::MAX] {
        assert!(OmniTrainConfig { rare_class_oversample: bad_os, ..tdef.clone() }.validate(&mcfg).is_err());
    }
    for mode in [OmniTrainMode::Joint, OmniTrainMode::WorldSelfSupervised] {
        let mut c = OmniTrainConfig {
            mode,
            use_ema: false,
            objective: OmniObjectiveConfig { perceptual_loss_weight: 0.1, ..ocfg.clone() },
            ..tdef.clone()
        };
        assert!(c.validate(&mcfg).is_err());
        c.use_ema = true;
        c.validate(&mcfg).unwrap();
    }
    OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        use_ema: false,
        objective: OmniObjectiveConfig { perceptual_loss_weight: 0.1, ..ocfg },
        ..tdef
    }
    .validate(&mcfg)
    .unwrap();

    // Gamma stays in no-decay `bn` group for both AdamW & MuSgd.
    for choice in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let opt = OmniTrainConfig { optimizer: choice, weight_decay: 1e-2, ..OmniTrainConfig::default() }
            .build_optimizer(&m64)
            .unwrap();
        let bn = opt.groups().iter().find(|g| g.name == "bn").unwrap();
        assert_eq!(bn.weight_decay, 0.0);
        for gn in ["predictive_gate.p3.gamma", "predictive_gate.p4.gamma", "predictive_gate.p5.gamma"] {
            assert!(bn.params.iter().any(|(n, _)| n == gn));
        }
    }
}
