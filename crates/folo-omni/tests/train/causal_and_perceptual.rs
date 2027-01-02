//! Causal high-`t` FuturePyramid calibration, zero-`x1` leakage under context corruption,
//! self-perceptual loss gradient isolation, and `prior_grad_scale` exact scaling tests.

use folo_nn::{EmaPowerConfig, ModelEma};
use folo_omni::objective::scale_perception_ctx_grad;

use crate::prelude::*;
use crate::{set_fields, *};

#[test]
fn causal_priors_high_t_calibration_and_context_corrupt_have_zero_x1_leakage() {
    let model =
        new_model(tiny_arena_model_cfg(2, 8).with_reward_done(false).with_predictive_fusion(true), 701);
    perturb_zero_inits(&model, 702);

    let mut rng = Rng::seed(703);
    let (x1_a, ctx, act, mem) = step_inputs(4, 2, 8, &mut rng);
    let mem = mem.unwrap();
    let x1_b = x1_a.mul_scalar(-2.0).unwrap().add_scalar(0.6).unwrap().clamp(-1.0, 1.0).unwrap();
    let boxes = tiny_boxes(&[
        (0, 0.4, 0.4, 0.25, 0.25),
        (1, 0.6, 0.5, 0.25, 0.25),
        (2, 0.3, 0.7, 0.20, 0.20),
        (3, 0.7, 0.3, 0.22, 0.22),
    ]);
    let step = |obj: &OmniObjective, x1: &Tensor, seed: u64| {
        joint_step_opt(obj, &model, None, x1, &ctx, &act, Some(&boxes), Some(&mem), seed).unwrap()
    };

    let mut prev_bits = None;
    for temporal_det_weight in [0.5f32, 0.0] {
        let obj = OmniObjective::new(set_fields!(clean_obj_cfg();
            t_zero_prob = 0.0, logit_mean = 3.0, logit_std = 0.01, det_loss_weight = 0.0,
            future_feat_weight = 0.25, future_det_weight = 0.5, temporal_corrupt_prob = 0.5, temporal_det_weight = temporal_det_weight,
        ))
        .unwrap();
        let (la, lb) = (step(&obj, &x1_a, 704), step(&obj, &x1_b, 704));
        assert!(
            la.is_finite()
                && la.future_det > 0.0
                && la.future_feat > 0.0
                && la.future_det.to_bits() == lb.future_det.to_bits()
        );
        if let Some(prev) = prev_bits {
            assert_eq!(la.future_det.to_bits(), prev);
        }
        prev_bits = Some(la.future_det.to_bits());
        assert_param_grads_nonzero(
            &model,
            &la.total.backward().unwrap(),
            &[
                "future_adapter.proj3.conv.weight",
                "future_adapter.down4.conv.weight",
                "future_adapter.down5.conv.weight",
            ],
            1e-7,
        );
    }

    let mut clean_f3_t0 = None;
    for t_zero_prob in [0.0f32, 1.0] {
        let mk = |ctx_corr: f32, temp_w: f32| {
            OmniObjective::new(set_fields!(clean_obj_cfg();
                t_zero_prob = t_zero_prob, logit_mean = 0.0, logit_std = 1.0, future_feat_weight = 0.25,
                future_det_weight = 0.25, temporal_corrupt_prob = 1.0, context_corrupt_prob = ctx_corr, temporal_det_weight = temp_w,
            ))
            .unwrap()
        };
        let (l_ref, l_s, l_m_a, l_m_b, l_p) = (
            step(&mk(0.0, 0.0), &x1_a, 777),
            step(&mk(0.0, 0.5), &x1_a, 777),
            step(&mk(1.0, 0.5), &x1_a, 777),
            step(&mk(1.0, 0.5), &x1_b, 777),
            step(&mk(0.5, 0.5), &x1_a, 777),
        );
        assert!(
            (l_p.future_feat - l_ref.future_feat).abs() < 1e-5
                && (l_p.future_det - l_ref.future_det).abs() < 1e-5
        );
        let (pa, pb, ps) =
            (l_m_a.temporal_prior.unwrap(), l_m_b.temporal_prior.unwrap(), l_s.temporal_prior.unwrap());
        for (ta, tb, ts) in [(&pa.f3, &pb.f3, &ps.f3), (&pa.f4, &pb.f4, &ps.f4), (&pa.f5, &pb.f5, &ps.f5)] {
            assert!(!ta.requires_grad() && !tb.requires_grad() && f32_vec(ta) != f32_vec(ts));
            assert_bits_eq(ta, tb, "causal temporal prior leaked x1");
        }
        if let Some(prev) = clean_f3_t0.as_ref() {
            assert_bits_eq(prev, &ps.f3, "t_zero=1 vs 0");
        }
        clean_f3_t0 = Some(ps.f3);
    }
}

#[test]
fn self_perceptual_loss_isolation_and_prior_grad_scale_exactness() {
    let mut rng = Rng::seed(713);
    let (x1, ctx, act, _) = step_inputs(2, 2, 0, &mut rng);
    let boxes = tiny_boxes(&[(0, 0.4, 0.4, 0.25, 0.25), (2, 0.6, 0.55, 0.25, 0.25)]);

    let mcfg = tiny_arena_model_cfg(2, 0).with_object_prior(false).with_reward_done(false);
    let student = new_model(mcfg.clone(), 711);
    perturb_zero_inits(&student, 712);
    let mk_ema =
        |s: &folo_omni::FoloOmniModel| ModelEma::with_power(clone_w(s), s, EmaPowerConfig::new(0.0)).unwrap();
    let ema = mk_ema(&student);

    let mk_p = |det_w: f32, perc_w: f32| {
        OmniObjective::new(set_fields!(zero_aux_obj_cfg(); t_zero_prob = 0.5, obj_flow_weight = 0.0, det_loss_weight = det_w, perceptual_loss_weight = perc_w)).unwrap()
    };
    let perc_only = mk_p(0.0, 0.5);
    let ol =
        joint_step_opt(&perc_only, &student, Some(ema.module()), &x1, &ctx, &act, None, None, 714).unwrap();
    assert!(
        ol.is_finite()
            && ol.perceptual > 0.0
            && (ol.total_value - (ol.flow + 0.5 * ol.perceptual)).abs() < 1e-5
    );
    let grads = ol.total.backward().unwrap();
    assert_grad_nonzero(&grads, &find_param(&student, "dynamics.out_conv.weight"), 1e-7, "dynamics.out_conv");
    assert!(
        student
            .named_parameters()
            .into_iter()
            .filter(|(n, _)| n.starts_with("encoder."))
            .all(|(_, p)| grads.get(&p).is_none())
    );
    assert!(ema.module().named_parameters().into_iter().all(|(_, p)| grads.get(&p).is_none()));

    let step_det = |obj: &OmniObjective| {
        joint_step_opt(obj, &student, Some(ema.module()), &x1, &ctx, &act, Some(&boxes), None, 715).unwrap()
    };
    let (g0, g1) = (
        step_det(&mk_p(0.25, 0.0)).total.backward().unwrap(),
        step_det(&mk_p(0.25, 0.5)).total.backward().unwrap(),
    );
    for (n, p) in student.named_parameters() {
        if n.starts_with("encoder.") {
            assert_bits_eq(g0.get(&p).unwrap(), g1.get(&p).unwrap(), &n);
        }
    }
    let out_w = find_param(&student, "dynamics.out_conv.weight");
    assert!(max_abs_diff(&to_cpu_f32(g0.get(&out_w).unwrap()), &to_cpu_f32(g1.get(&out_w).unwrap())) > 1e-5);

    for t_opt in [None, Some(&student)] {
        assert_eq!(
            joint_step_opt(&perc_only, &student, t_opt, &x1, &ctx, &act, None, None, 716).unwrap().perceptual,
            0.0
        );
    }
    assert!(
        joint_step_opt(&perc_only, &student, Some(&clone_w(&student)), &x1, &ctx, &act, None, None, 721)
            .is_err()
    );
    let lat_cfg =
        tiny_disc_cfg([128, 128], 3, 2, 4).with_latent(4, 4).with_object_prior(false).with_reward_done(false);
    let (lat_m, lat_t) = (new_model(lat_cfg.clone(), 717), new_model(lat_cfg, 718));
    assert!(joint_step_opt(&perc_only, &student, Some(&lat_t), &x1, &ctx, &act, None, None, 720).is_err());
    assert_eq!(
        joint_step_opt(
            &perc_only,
            &lat_m,
            Some(&lat_t),
            &randn([1, 4, 32, 32], 0.5, &mut rng),
            &randn([1, 8, 32, 32], 0.5, &mut rng),
            &t_u32(&[0, 1], [1, 2]),
            None,
            None,
            719
        )
        .unwrap()
        .perceptual,
        0.0
    );

    let ckpt_s = new_model(mcfg.with_grad_checkpoint(true), 722);
    perturb_zero_inits(&ckpt_s, 724);
    let ckpt_ema = mk_ema(&ckpt_s);
    let lc = joint_step_opt(&perc_only, &ckpt_s, Some(ckpt_ema.module()), &x1, &ctx, &act, None, None, 726)
        .unwrap();
    assert!(lc.is_finite() && lc.perceptual > 0.0);
    assert_grad_nonzero(
        &lc.total.backward().unwrap(),
        &find_param(&ckpt_s, "dynamics.out_conv.weight"),
        1e-7,
        "ckpt dynamics",
    );

    let op_model =
        new_model(tiny_arena_model_cfg(2, 0).with_object_prior(true).with_reward_done(false), 8303);
    perturb_zero_inits(&op_model, 8304);
    let raw_pctx = op_model.extract_perception_context(&ctx).unwrap();
    assert_bits_eq(&raw_pctx.n3, &scale_perception_ctx_grad(&raw_pctx, 0.25).unwrap().n3, "scale_pctx");
    let run_alpha = |alpha: f32| {
        let obj = OmniObjective::new(set_fields!(zero_aux_obj_cfg(); t_zero_prob = 1.0, obj_flow_weight = 0.0, prior_grad_scale = alpha)).unwrap();
        let l = joint_step_opt(&obj, &op_model, None, &x1, &ctx, &act, None, None, 5).unwrap();
        (l.flow, l.total.backward().unwrap())
    };
    let ((f1, g1), (f25, g25), (f0, g0)) = (run_alpha(1.0), run_alpha(0.25), run_alpha(0.0));
    assert!(f1.to_bits() == f25.to_bits() && f1.to_bits() == f0.to_bits());
    let dw = find_param(&op_model, "dynamics.out_conv.weight");
    assert_bits_eq(g1.get(&dw).unwrap(), g25.get(&dw).unwrap(), "dyn 0.25");
    assert_bits_eq(g1.get(&dw).unwrap(), g0.get(&dw).unwrap(), "dyn 0.0");
    for name in ["encoder.stem_conv.conv.weight", "neck.out3_proj.conv.weight"] {
        let p = find_param(&op_model, name);
        let (v1, v25) = (f32_vec(g1.get(&p).unwrap()), f32_vec(g25.get(&p).unwrap()));
        assert!(v1.iter().any(|v| v.abs() > 1e-6) && g0.get(&p).is_none());
        assert!(v1.iter().zip(&v25).all(|(&a, &b)| (b - 0.25 * a).abs() <= 1e-5 + 1e-4 * a.abs()));
    }
}
