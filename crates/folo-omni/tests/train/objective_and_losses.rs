//! Objective loss math, finite-difference `grad_check`, frame corruption, weight-map invariants,
//! and config validation tests.

use folo_core::testing::{GradCheck, grad_check_with};
use folo_omni::objective::{
    corrupt_target_frames_with_small_entity_knockout, laplacian_pyramid_flow_loss, straight_flow_loss,
};
use folo_world::WorldOptimizerChoice;

use crate::prelude::*;
use crate::{set_fields, *};

#[test]
fn flow_motion_laplacian_straight_and_jepa_grad_checks_and_invariants() {
    let mut rng = Rng::seed(101);
    let center = mk_box(0, 0.5, 0.5, 0.25, 0.25);

    // 1. Object weight map + motion salience + combine invariants.
    let w_obj =
        build_object_weight_map(&[vec![center], vec![center]], 32, 32, 0.0, 3.0, Device::Cpu).unwrap();
    let wv = f32_vec(&w_obj);
    assert!(
        (wv.iter().map(|&v| v as f64).sum::<f64>() / wv.len() as f64 - 1.0).abs() < 1e-5
            && ((wv[16 * 32 + 16] / wv[0]) - 4.0).abs() < 1e-4
    );

    let zero_f = Tensor::zeros([2, 3, 32, 32]);
    let mut x1_buf = vec![0.0f32; 2 * 3 * 32 * 32];
    for ch in 0..3 {
        for py in 12..16 {
            x1_buf[ch * 1024 + py * 32 + 12..ch * 1024 + py * 32 + 16].fill(1.0);
        }
    }
    let sal = build_motion_salience_map(&Tensor::from_vec(x1_buf, [2, 3, 32, 32]).unwrap(), &zero_f).unwrap();
    let w_joint = combine_object_and_motion_weight_map(&w_obj, &sal, 2.0).unwrap();
    let jv = f32_vec(&w_joint);
    assert!(
        !w_joint.requires_grad()
            && (jv.iter().map(|&v| v as f64).sum::<f64>() / jv.len() as f64 - 1.0).abs() < 1e-5
            && jv[14 * 32 + 14] > jv[0] * 2.0
    );
    assert!(
        combine_object_and_motion_weight_map(&Tensor::zeros([0, 1, 4, 4]), &Tensor::zeros([0, 1, 4, 4]), 1.0)
            .is_err()
    );

    let mut br_data = vec![0.0f32; 16];
    br_data[15] = 1.0;
    let w_nd = f32_vec(
        &build_pseudo_saliency_weight_map(&Tensor::from_vec(br_data, [1, 1, 4, 4]).unwrap(), [10, 10], 3.0)
            .unwrap(),
    );
    assert!(((w_nd[99] / w_nd[0]) - 4.0).abs() < 1e-4);

    // 2. Finite-difference grad checks: weighted flow + edge, Laplacian (16x16 & 7x7), straight-flow, JEPA cosine.
    let gc = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 42 };
    let gc1 = |x: &Tensor, f: &dyn Fn(&Tensor) -> folo_core::Result<Tensor>| {
        grad_check_with(|xs| f(&xs[0]), std::slice::from_ref(x), &gc).unwrap()
    };
    let (pred16, tgt16) = (randn([1, 3, 16, 16], 0.5, &mut rng), randn([1, 3, 16, 16], 0.5, &mut rng));
    let w16 = build_object_weight_map(&[vec![center]], 16, 16, 2.0, 3.0, Device::Cpu).unwrap();
    gc1(&pred16, &|x| {
        let err = x.sub(&tgt16)?;
        let mse = err.square()?.mul(&w16)?.mean_all()?;
        let l1 = err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mul(&w16)?.mean_all()?;
        let dx = err.narrow(3, 1, 15)?.sub(&err.narrow(3, 0, 15)?)?;
        let wx = w16.narrow(3, 1, 15)?.add(&w16.narrow(3, 0, 15)?)?.mul_scalar(0.5)?;
        let dy = err.narrow(2, 1, 15)?.sub(&err.narrow(2, 0, 15)?)?;
        let wy = w16.narrow(2, 1, 15)?.add(&w16.narrow(2, 0, 15)?)?.mul_scalar(0.5)?;
        let edge =
            dx.square()?.mul(&wx)?.mean_all()?.add(&dy.square()?.mul(&wy)?.mean_all()?)?.mul_scalar(0.5)?;
        mse.add(&l1.mul_scalar(0.10)?)?.add(&edge.mul_scalar(0.20)?)
    });

    let (err7, w7) = (
        randn([1, 2, 7, 7], 0.5, &mut rng),
        build_object_weight_map(&[vec![center]], 7, 7, 1.0, 2.0, Device::Cpu).unwrap(),
    );
    for (x_in, w_in) in [(&pred16, &w16), (&err7, &w7)] {
        gc1(x_in, &|x| Ok(laplacian_pyramid_flow_loss(x, w_in).unwrap()));
    }
    assert_eq!(
        laplacian_pyramid_flow_loss(&Tensor::full([1, 3, 16, 16], 0.75), &Tensor::ones([1, 1, 16, 16]))
            .unwrap()
            .item::<f32>()
            .unwrap(),
        0.0
    );
    gc1(&pred16, &|x| Ok(straight_flow_loss(x, &tgt16, &w16).unwrap()));

    let mk_pyr =
        |r: &mut Rng| [randn([2, 6, 4, 4], 0.5, r), randn([2, 8, 2, 2], 0.5, r), randn([2, 8, 1, 1], 0.5, r)];
    let ([f3, f4, f5], [tn3, tn4, tn5]) = (mk_pyr(&mut rng), mk_pyr(&mut rng));
    let mk_fp = |a: &[Tensor]| FuturePyramid { f3: a[0].clone(), f4: a[1].clone(), f5: a[2].clone() };
    let mk_nk =
        |a: [Tensor; 3]| OmniNeckFeatures { n2: None, n3: a[0].clone(), n4: a[1].clone(), n5: a[2].clone() };
    let (jepa_tgt, w4d) = (mk_nk([tn3, tn4, tn5]), t_f32(&[0.5, 0.9], [2, 1, 1, 1]));
    grad_check_with(
        |xs| Ok(jepa_future_feat_loss(&mk_fp(xs), &jepa_tgt, &w4d, 0.5).unwrap()),
        &[f3.clone(), f4.clone(), f5.clone()],
        &gc,
    )
    .unwrap();

    // Zero-tensor safety + F16 autocast safety.
    let lf = [&f3, &f4, &f5].map(|t| t.detach().requires_grad_());
    let f16 = |t: &Tensor| t.to_dtype(DType::F16).unwrap();
    let f16_loss = with_autocast(true, || {
        jepa_future_feat_loss(
            &mk_fp(&lf.each_ref().map(f16)),
            &mk_nk([f16(&jepa_tgt.n3), f16(&jepa_tgt.n4), f16(&jepa_tgt.n5)]),
            &f16(&w4d),
            0.5,
        )
        .unwrap()
    });
    assert!(f16_loss.dtype() == DType::F32 && f16_loss.item::<f32>().unwrap().is_finite());
    let f16_gs = f16_loss.backward().unwrap();
    assert!(lf.iter().all(|l| f32_vec(f16_gs.get(l).unwrap()).iter().all(|v| v.is_finite())));
}

#[test]
fn joint_step_gate_adapter_grad_checks_jepa_ema_corruption_and_guards() {
    use folo_vision::boxes::Xyxy;
    use folo_vision::loss::{ImageTargets, LossConfig, assign_batch};

    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(true).with_iou_head(true);
    let (model, teacher) = (new_model(mcfg.clone(), 11), new_model(mcfg, 13));
    perturb_zero_inits(&model, 12);
    perturb_zero_inits(&teacher, 14);
    freeze_model(&teacher);

    let mut rng = Rng::seed(15);
    let (x1, ctx, _, _) = step_inputs(2, 2, 0, &mut rng);
    let (act, rew, done) = (
        t_u32(&[1, 2, 3, 4], [2, 2]),
        t_f32(&[0.5, -0.25], [2]),
        Tensor::from_vec(vec![0u8, 1], [2]).unwrap(),
    );
    let boxes = tiny_boxes(&[(0, 0.4, 0.4, 0.25, 0.25), (2, 0.65, 0.55, 0.25, 0.25)]);

    // 1. Full Joint step + teacher zero-grad isolation + empty GT box safety.
    let obj = OmniObjective::new(set_fields!(clean_obj_cfg();
        t_zero_prob = 1.0, det_loss_weight = 0.25, iou_loss_weight = 0.25, future_feat_weight = 0.5,
        future_det_weight = 0.5, temporal_corrupt_prob = 1.0, temporal_det_weight = 0.5,
        laplacian_flow_weight = 0.25, shortcut_consistency_weight = 0.5, shortcut_dt = 0.25,
        shortcut_batch_fraction = 0.5, flow_straightness_weight = 0.2, straightness_batch_fraction = 0.5,
    ))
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
            && loss.shortcut > 0.0
            && loss.straightness > 0.0
    );
    let grads = loss.total.backward().unwrap();
    assert_param_grads_nonzero(
        &model,
        &grads,
        &[
            "future_adapter.proj3.conv.weight",
            "predictive_gate.p3.gamma",
            "detect_head.box.p3.iou_out.weight",
            "dynamics.out_conv.weight",
        ],
        1e-12,
    );
    assert!(teacher.named_parameters().iter().all(|(_, tp)| grads.get(tp).is_none()));
    assert!(
        joint_step_opt(&obj, &model, None, &x1, &ctx, &act, Some(&[vec![], vec![]]), None, 80)
            .unwrap()
            .is_finite()
    );

    // 2. Direct finite-diff grad checks on PredictiveFusionGate::p3 & FuturePyramidAdapter.
    let gate = model.predictive_gate.as_ref().unwrap();
    copy_no_grad(&gate.p3.gamma, &randn(gate.p3.gamma.dims(), 0.3, &mut rng));
    let gc = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 77 };
    grad_check_with(
        |xs| gate.p3.forward(&xs[0], &xs[1]).unwrap().square()?.mean_all(),
        &[randn([1, 48, 4, 4], 0.5, &mut rng), randn([1, 48, 4, 4], 0.5, &mut rng)],
        &gc,
    )
    .unwrap();
    grad_check_with(
        |xs| {
            let fp = model.future_adapter.forward(&xs[0], &xs[1]).unwrap();
            fp.f3.square()?.mean_all()?.add(&fp.f4.square()?.mean_all()?)?.add(&fp.f5.square()?.mean_all()?)
        },
        &[randn([1, 64, 4, 4], 0.4, &mut rng), randn([1, 64], 0.4, &mut rng)],
        &gc,
    )
    .unwrap();

    // 3. V-JEPA EMA target + perceptual reuse + small-entity knockout + eps_free rescue + no-decay gamma group.
    let run_ss = |jepa_ema: bool, perc_w: f32| {
        let o = OmniObjective::new(set_fields!(clean_obj_cfg(); t_zero_prob = 1.0, future_feat_weight = 0.5, jepa_cosine_weight = 0.5, jepa_use_ema_target = jepa_ema, perceptual_loss_weight = perc_w)).unwrap();
        o.compute_world_self_supervised_step(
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
    assert!(
        (l_stu.future_feat - l_ema.future_feat).abs() > 1e-5
            && (l_ema.future_feat - l_reuse.future_feat).abs() < 1e-6
            && l_reuse.perceptual > 0.0
    );

    let bright = Tensor::full([4, 3, 64, 64], 0.8);
    let mut sb = vec![mk_box(0, 0.5, 0.5, 4.0 / 64.0, 4.0 / 64.0)];
    sb.extend((0..4).map(|i| mk_box(1, 0.1 + i as f32 * 0.15, 0.15, 8.0 / 64.0, 6.0 / 64.0)));
    let (ko, kdid) = corrupt_target_frames_with_small_entity_knockout(
        &bright,
        Some(&vec![sb; 4]),
        1.0,
        1.0,
        true,
        &mut Rng::seed(8502),
    )
    .unwrap();
    let kov = f32_vec(&ko);
    assert!(kdid && (kov[32 * 64 + 32] + 1.0).abs() < 1e-6 || kov[32 * 64 + 32].abs() < 1e-6);

    let ocfg = OmniObjectiveConfig::default();
    let m64 = new_model(tiny_disc_cfg([64, 64], 3, 2, 4).with_predictive_fusion(true), 91);
    let (head, _, _) = m64.forward_vision(&randn([1, 3, 64, 64], 0.3, &mut Rng::seed(92))).unwrap();
    let tiny_gt =
        vec![ImageTargets { boxes: vec![Xyxy::new(30.0, 30.0, 34.0, 34.0)], labels: vec![0], weights: None }];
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

    for choice in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let opt = OmniTrainConfig { optimizer: choice, weight_decay: 1e-2, ..OmniTrainConfig::default() }
            .build_optimizer(&m64)
            .unwrap();
        let bn = opt.groups().iter().find(|g| g.name == "bn").unwrap();
        assert!(bn.weight_decay == 0.0 && bn.params.iter().any(|(n, _)| n == "predictive_gate.p3.gamma"));
    }
}
