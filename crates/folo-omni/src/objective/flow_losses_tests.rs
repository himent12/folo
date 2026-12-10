use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_vision::model::HeadMode;
use folo_world::WorldActionConfig;

use super::flow_losses::{
    TeacherPerceptionCacheGuard, compute_straight_flow_reference, laplacian_pyramid_flow_loss, scale_grad,
    scale_perception_ctx_grad, self_perceptual_feature_loss, straight_flow_loss, straight_flow_t_hi,
    teacher_ctx_cache_debug_state,
};
use super::temporal::extract_perception_and_optional_head;
use super::{OmniObjective, OmniObjectiveConfig};
use crate::config::{OmniModelConfig, OmniScale};
use crate::model::{FoloOmniModel, OmniPerceptionContext};

#[test]
fn self_perceptual_feature_loss_grad_check_identity_and_zero_safety() {
    let mut rng = Rng::seed(2026);
    let p3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng);
    let p4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng);
    let p5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng);
    let q3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng);
    let q4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng);
    let q5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng);
    let t_weight = Tensor::from_slice(&[0.25f32, 0.90], [2, 1, 1, 1]).unwrap();

    grad_check_with(
        |xs| Ok(self_perceptual_feature_loss([&xs[0], &xs[1], &xs[2]], [&q3, &q4, &q5], &t_weight).unwrap()),
        &[p3.clone(), p4.clone(), p5.clone()],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 17 },
    )
    .unwrap();

    let identical = self_perceptual_feature_loss([&q3, &q4, &q5], [&q3, &q4, &q5], &t_weight)
        .unwrap()
        .item::<f32>()
        .unwrap();
    assert_eq!(identical, 0.0, "ordinary identical vectors must have exact 0.0 loss, got {identical}");

    for scale in [1e-3f32, 0.0f32] {
        let l3 = p3.mul_scalar(scale).unwrap().detach().requires_grad_();
        let l4 = p4.mul_scalar(scale).unwrap().detach().requires_grad_();
        let l5 = p5.mul_scalar(scale).unwrap().detach().requires_grad_();
        let t3 = l3.detach();
        let t4 = l4.detach();
        let t5 = l5.detach();
        let loss = self_perceptual_feature_loss([&l3, &l4, &l5], [&t3, &t4, &t5], &t_weight).unwrap();
        let val = loss.item::<f32>().unwrap();
        assert_eq!(val, 0.0, "scale={scale}: identical vectors must have exact 0.0 loss, got {val}");
        let grads = loss.backward().unwrap();
        for (name, leaf) in [("p3", &l3), ("p4", &l4), ("p5", &l5)] {
            let g = grads.get(leaf).expect("grad present").to_vec::<f32>().unwrap();
            assert!(
                g.iter().all(|&v| v.is_finite() && v == 0.0),
                "scale={scale}: identical {name} must have exact 0.0 finite grad"
            );
        }
    }

    let z3 = Tensor::zeros([2, 6, 4, 4]).requires_grad_();
    let z4 = Tensor::zeros([2, 8, 2, 2]).requires_grad_();
    let z5 = Tensor::zeros([2, 8, 1, 1]).requires_grad_();
    let z_loss = self_perceptual_feature_loss([&z3, &z4, &z5], [&q3, &q4, &q5], &t_weight).unwrap();
    let z_val = z_loss.item::<f32>().unwrap();
    assert!(z_val.is_finite() && z_val > 0.0);
    let grads = z_loss.backward().unwrap();
    for (name, leaf) in [("p3", &z3), ("p4", &z4), ("p5", &z5)] {
        let g = grads.get(leaf).expect("grad present").to_vec::<f32>().unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "non-finite zero-pred grad on {name}");
    }
}

#[test]
fn laplacian_pyramid_and_straight_flow_and_scale_grad_unit_grad_checks() {
    let mut rng = Rng::seed(2027);
    let err = Tensor::randn([2, 3, 8, 8], 0.0, 0.5, &mut rng);
    let w_raw = Tensor::rand_uniform([2, 1, 8, 8], 0.5, 2.5, &mut rng);
    let w_mean = w_raw.mean_all().unwrap();
    let w = w_raw.div(&w_mean).unwrap().detach();

    // 1. Laplacian pyramid flow loss finite-diff grad check (even 8x8 and odd 7x7).
    grad_check_with(
        |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w).unwrap()),
        std::slice::from_ref(&err),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 31 },
    )
    .unwrap();

    let err_odd = Tensor::randn([1, 2, 7, 7], 0.0, 0.5, &mut rng);
    let w_odd = Tensor::ones([1, 1, 7, 7]);
    grad_check_with(
        |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w_odd).unwrap()),
        std::slice::from_ref(&err_odd),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 32 },
    )
    .unwrap();

    // Exact zero residual -> exact 0.0 loss and 0.0 grad.
    let zero_leaf = Tensor::zeros([1, 3, 8, 8]).requires_grad_();
    let z_lap = laplacian_pyramid_flow_loss(&zero_leaf, &Tensor::ones([1, 1, 8, 8])).unwrap();
    assert_eq!(z_lap.item::<f32>().unwrap(), 0.0);
    let zg = z_lap.backward().unwrap().get(&zero_leaf).unwrap().to_vec::<f32>().unwrap();
    assert!(zg.iter().all(|&v| v == 0.0));

    // 2. Straight-Flow loss finite-diff grad check.
    let x1_ref = Tensor::randn([2, 3, 8, 8], 0.0, 0.5, &mut rng);
    grad_check_with(
        |xs| Ok(straight_flow_loss(&xs[0], &x1_ref, &w).unwrap()),
        std::slice::from_ref(&err),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 33 },
    )
    .unwrap();

    // 3. scale_grad bit-identical forward + exact alpha-scaled backward.
    let x = Tensor::randn([2, 4, 4, 4], 0.0, 0.7, &mut rng);
    let x_bits: Vec<u32> = x.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    for alpha in [0.0f32, 0.25, 0.3, 1.0] {
        let leaf = x.detach().requires_grad_();
        let y = scale_grad(&leaf, alpha).unwrap();
        let y_bits: Vec<u32> = y.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(x_bits, y_bits, "alpha={alpha}: forward must be bit-identical");

        let coef = Tensor::randn(x.dims(), 0.0, 1.0, &mut rng);
        let loss = y.mul(&coef).unwrap().sum_all().unwrap();
        if alpha == 0.0 {
            assert!(!y.requires_grad(), "alpha=0 must detach cleanly with zero tape overhead");
            assert!(!loss.requires_grad(), "alpha=0 loss must not require grad");
        } else {
            let grads = loss.backward().unwrap();
            let c_vals = coef.to_vec::<f32>().unwrap();
            let g_vals = grads.get(&leaf).unwrap().to_vec::<f32>().unwrap();
            for (&g, &c) in g_vals.iter().zip(&c_vals) {
                assert!((g - c * alpha).abs() < 1e-5, "alpha={alpha}: got {g}, want {}", c * alpha);
            }
        }
    }

    // Inside no_grad(), scale_grad and scale_perception_ctx_grad short-circuit immediately with
    // bit-identical detached output regardless of alpha.
    let leaf_ng = x.detach().requires_grad_();
    let ctx_ng = OmniPerceptionContext {
        n3: leaf_ng.clone(),
        n4: leaf_ng.clone(),
        n5: leaf_ng.clone(),
        s3: leaf_ng.clone(),
        s4: leaf_ng.clone(),
        s5: leaf_ng.clone(),
        delta_n3: leaf_ng.clone(),
        scene_vec: leaf_ng.clone(),
    };
    for alpha in [0.0f32, 0.25, 1.0] {
        let (y_ng, pctx_ng) = {
            let _ng = no_grad();
            (scale_grad(&leaf_ng, alpha).unwrap(), scale_perception_ctx_grad(&ctx_ng, alpha).unwrap())
        };
        assert!(!y_ng.requires_grad(), "alpha={alpha}: scale_grad inside no_grad() must detach");
        let y_ng_bits: Vec<u32> = y_ng.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(x_bits, y_ng_bits, "alpha={alpha}: no_grad forward must be bit-identical");
        for t in [
            &pctx_ng.n3,
            &pctx_ng.n4,
            &pctx_ng.n5,
            &pctx_ng.s3,
            &pctx_ng.s4,
            &pctx_ng.s5,
            &pctx_ng.delta_n3,
            &pctx_ng.scene_vec,
        ] {
            assert!(
                !t.requires_grad(),
                "alpha={alpha}: scale_perception_ctx_grad inside no_grad() must detach"
            );
        }
    }
}

#[test]
fn straight_flow_t_hi_ordering_and_positive_chord_supervision() {
    // 1. Direct formula invariants across [0.0, 0.95] (including t = 0.90 and t = 0.95) plus
    //    clamping safety for out-of-range callers.
    for &(t, want_t_hi, want_lambda) in &[
        (0.0f32, 0.25f32, 0.25f32),
        (0.25, 0.50, 1.0 / 3.0),
        (0.50, 0.75, 0.50),
        (0.75, 0.875, 0.50),
        (0.90, 0.95, 0.50),
        (0.95, 0.975, 0.50),
    ] {
        let t_hi = straight_flow_t_hi(t);
        assert!(t_hi > t && t_hi < 1.0, "t={t}: expected t < t_hi < 1.0, got t_hi={t_hi}");
        assert!((t_hi - want_t_hi).abs() < 1e-6, "t={t}: got t_hi={t_hi}, want {want_t_hi}");
        let lambda = (t_hi - t) / (1.0 - t);
        assert!(
            (0.25 - 1e-6..=0.50 + 1e-6).contains(&lambda),
            "t={t}: chord weight lambda={lambda} outside [0.25, 0.50]"
        );
        assert!((lambda - want_lambda).abs() < 1e-5, "t={t}: got lambda={lambda}, want {want_lambda}");
    }
    assert!((straight_flow_t_hi(1.0) - 0.99).abs() < 1e-6);
    assert!((straight_flow_t_hi(-0.2) - 0.25).abs() < 1e-6);

    // 2. End-to-end `compute_straight_flow_reference`:
    //    (a) With an oracle anchor (`c_last = x1 = +0.5`, `z0 = -0.5`, zero-init `out_conv`),
    //        every row t in [0.0, 0.50, 0.90, 0.95] hits the exact fixed-point velocity
    //        `(x1_ref - x_t) / (1 - t) == 1.0` (inverting `decode_velocity`'s `0.05` floor at
    //        `t_hi = 0.975` as well as never negating velocity supervision).
    //    (b) With perturbed dynamics weights, `compute_straight_flow_reference` matches a
    //        direct teacher forward evaluated at exact `t_hi = [0.25, 0.75, 0.95, 0.975]`
    //        and strictly differs from the old buggy `t_hi = 0.90` clamp at `t = 0.95`.
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_object_prior(false)
    .with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(2028)).unwrap();
    let t_vals = [0.0f32, 0.50, 0.90, 0.95];
    let b = t_vals.len();
    let x1 = Tensor::full([b, 3, 32, 32], 0.5);
    let z0 = Tensor::full([b, 3, 32, 32], -0.5);
    let ctx = Tensor::full([b, 6, 32, 32], 0.5);
    let tau = Tensor::zeros([b]);
    let act = Tensor::from_vec(vec![0u32; b * 2], [b, 2]).unwrap();

    let x1_ref_oracle = compute_straight_flow_reference(
        &model,
        None,
        &x1,
        &z0,
        &ctx,
        &t_vals,
        &tau,
        &act,
        None,
        b,
        b,
        false,
        Device::Cpu,
    )
    .unwrap();
    let oracle_vals = x1_ref_oracle.to_vec::<f32>().unwrap();
    let stride = 3 * 32 * 32;
    for (bi, &t) in t_vals.iter().enumerate() {
        let x_t = (1.0 - t) * (-0.5) + t * 0.5;
        for &val in &oracle_vals[bi * stride..(bi + 1) * stride] {
            let implied_v = (val - x_t) / (1.0 - t);
            assert!(
                (implied_v - 1.0).abs() < 1e-5,
                "row {bi} (t={t}): expected exact oracle fixed-point velocity 1.0, got {implied_v}"
            );
        }
    }

    // Perturb `out_conv` so `x1_ref` varies non-trivially with `(x_{t_hi}, t_hi)`, verifying
    // `compute_straight_flow_reference` actually evaluates at `t_hi = [0.25, 0.75, 0.95, 0.975]`.
    perturb_model_zero_inits(&model, 2029);
    let x1_ref = compute_straight_flow_reference(
        &model,
        None,
        &x1,
        &z0,
        &ctx,
        &t_vals,
        &tau,
        &act,
        None,
        b,
        b,
        false,
        Device::Cpu,
    )
    .unwrap();
    let eval_at_t = |ts: &[f32]| -> Vec<f32> {
        let _ng = no_grad();
        let td = Tensor::from_slice(ts, [b]).unwrap();
        let t4 = td.reshape([b, 1, 1, 1]).unwrap();
        let om = t4.rsub_scalar(1.0).unwrap();
        let x_hi = om.mul(&z0).unwrap().add(&t4.mul(&x1).unwrap()).unwrap();
        let v =
            model.predict_velocity_omni(&x_hi, &ctx, &td, &tau, &act, None, None, false).unwrap().velocity;
        let v_denom = om.maximum_scalar(0.05).unwrap();
        x_hi.add(&v_denom.mul(&v).unwrap()).unwrap().clamp(-1.0, 1.0).unwrap().to_vec::<f32>().unwrap()
    };
    let got = x1_ref.to_vec::<f32>().unwrap();
    let want = eval_at_t(&[0.25, 0.75, 0.95, 0.975]);
    let buggy_old = eval_at_t(&[0.25, 0.75, 0.90, 0.90]);
    let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_err < 1e-6, "compute_straight_flow_reference drifted from exact t_hi by {max_err}");
    let row3_diff_from_buggy = got[3 * stride..4 * stride]
        .iter()
        .zip(&buggy_old[3 * stride..4 * stride])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        row3_diff_from_buggy > 1e-3,
        "t=0.95 row must use t_hi=0.975 rather than buggy 0.90 (diff={row3_diff_from_buggy})"
    );
}

fn perturb_model_zero_inits(model: &FoloOmniModel, seed: u64) {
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
fn straight_flow_teacher_uses_own_perception_ctx_and_eval_o2o_safety() {
    let base_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_object_prior(true)
    .with_reward_done(false);
    let student = FoloOmniModel::new(base_cfg.clone(), &mut Rng::seed(8221)).unwrap();
    let teacher = FoloOmniModel::new(base_cfg.clone(), &mut Rng::seed(8222)).unwrap();
    perturb_model_zero_inits(&student, 8223);
    perturb_model_zero_inits(&teacher, 8224);
    for p in teacher.parameters() {
        p.set_requires_grad(false);
    }

    let mut data_rng = Rng::seed(8225);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let t0 = Tensor::zeros([2]);
    let tau0 = Tensor::zeros([2]);
    let t_hi = Tensor::full([2], 0.25);
    let w_ones = Tensor::ones([2, 1, 32, 32]);

    let mk_sf_obj = |det_w: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            obj_flow_weight: 0.0,
            det_loss_weight: det_w,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            flow_straightness_weight: 0.25,
            straightness_batch_fraction: 1.0,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
    };

    // 1. Separate `sf_teacher` with `object_prior = true` MUST extract its OWN perception ctx.
    let obj = mk_sf_obj(0.0);
    let (ol, _) = obj
        .compute_joint_step(
            &student,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            None,
            None,
            &mut Rng::seed(8226),
        )
        .unwrap();
    let (want_own, wrong_student) = {
        let _ng = no_grad();
        let mut r = Rng::seed(8226);
        let mut u = vec![0.0f32; 2];
        r.fill_normal(&mut u, obj.config().logit_mean, obj.config().logit_std);
        let _ = (r.next_f32(), r.next_f32());
        let z0 = Tensor::randn_on([2, 3, 32, 32], 0.0, 1.0, DType::F32, Device::Cpu, &mut r).unwrap();
        let x_t_hi = z0.mul_scalar(0.75).unwrap().add(&x1.mul_scalar(0.25).unwrap()).unwrap();
        let s_pctx = student.extract_perception_context(&ctx).unwrap();
        let t_pctx = teacher.extract_perception_context(&ctx).unwrap();
        let s_v = student
            .predict_velocity_omni(&z0, &ctx, &t0, &tau0, &act, None, Some(&s_pctx), false)
            .unwrap()
            .velocity;
        let x1_pred = z0.add(&s_v).unwrap();
        let ref_with = |pctx| {
            let v = teacher
                .predict_velocity_omni(&x_t_hi, &ctx, &t_hi, &tau0, &act, None, Some(pctx), false)
                .unwrap()
                .velocity;
            let r = x_t_hi.add(&v.mul_scalar(0.75).unwrap()).unwrap().clamp(-1.0, 1.0).unwrap();
            straight_flow_loss(&x1_pred, &r, &w_ones).unwrap().item::<f32>().unwrap()
        };
        (ref_with(&t_pctx), ref_with(&s_pctx))
    };
    assert!((want_own - wrong_student).abs() > 1e-4, "must distinguish teacher vs student ctx");
    assert!(
        (ol.straightness - want_own).abs() < 1e-5,
        "separate sf_teacher must use its own perception ctx: got {}, want {want_own} (student ctx: {wrong_student})",
        ol.straightness
    );
    let grads = ol.total.backward().unwrap();
    for (name, tp) in teacher.named_parameters() {
        assert!(grads.get(&tp).is_none(), "teacher param `{name}` must receive zero gradients");
    }

    // 2. Eval-mode O2O self-distillation (`teacher = None`, `o2o_head = true`, `det_loss > 0`):
    //    must NOT reuse eval-mode O2O saliency in `sf_teacher`; recomputes exact O2M saliency.
    let o2o_model = FoloOmniModel::new(base_cfg.clone().with_o2o_head(true), &mut Rng::seed(8227)).unwrap();
    perturb_model_zero_inits(&o2o_model, 8228);
    {
        let _ng = no_grad();
        let mut prng = Rng::seed(8229);
        for (name, p) in o2o_model.named_parameters() {
            if name.contains("detect_head.o2o.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 1.5, &mut prng)).unwrap();
            }
        }
    }
    o2o_model.eval();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
    ];
    let o2o_obj = mk_sf_obj(1.0);
    let (ol_eval, _) = o2o_obj
        .compute_joint_step(
            &o2o_model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(8230),
        )
        .unwrap();
    let (want_o2m, wrong_o2o) = {
        let _ng = no_grad();
        let mut r = Rng::seed(8230);
        let mut u = vec![0.0f32; 2];
        r.fill_normal(&mut u, o2o_obj.config().logit_mean, o2o_obj.config().logit_std);
        let _ = (r.next_f32(), r.next_f32());
        let z0 = Tensor::randn_on([2, 3, 32, 32], 0.0, 1.0, DType::F32, Device::Cpu, &mut r).unwrap();
        let x_t_hi = z0.mul_scalar(0.75).unwrap().add(&x1.mul_scalar(0.25).unwrap()).unwrap();
        let (pctx_o2o, head_opt, _) =
            extract_perception_and_optional_head(&o2o_model, &ctx, true, false, [32, 32], None).unwrap();
        assert_eq!(head_opt.unwrap().mode, HeadMode::O2o);
        let pctx_o2m = o2o_model.extract_perception_context(&ctx).unwrap();
        let s_v = o2o_model
            .predict_velocity_omni(&z0, &ctx, &t0, &tau0, &act, None, Some(&pctx_o2o), false)
            .unwrap()
            .velocity;
        let x1_pred = z0.add(&s_v).unwrap();
        let ref_with = |pctx| {
            let v = o2o_model
                .predict_velocity_omni(&x_t_hi, &ctx, &t_hi, &tau0, &act, None, Some(pctx), false)
                .unwrap()
                .velocity;
            let r = x_t_hi.add(&v.mul_scalar(0.75).unwrap()).unwrap().clamp(-1.0, 1.0).unwrap();
            straight_flow_loss(&x1_pred, &r, &w_ones).unwrap().item::<f32>().unwrap()
        };
        (ref_with(&pctx_o2m), ref_with(&pctx_o2o))
    };
    assert!((want_o2m - wrong_o2o).abs() > 1e-5, "must distinguish O2M vs O2O saliency");
    assert!(
        (ol_eval.straightness - want_o2m).abs() < 1e-5,
        "eval-mode O2O self-distillation must recompute O2M ctx for sf_teacher: got {}, want {want_o2m} (O2O ctx: {wrong_o2o})",
        ol_eval.straightness
    );

    // 3. `object_prior = false` with det + straightness + temporal + prior_grad_scale = 0.25
    //    must run cleanly without operating on placeholder 4-D `scene_vec`.
    let np_model = FoloOmniModel::new(base_cfg.with_object_prior(false), &mut Rng::seed(8231)).unwrap();
    perturb_model_zero_inits(&np_model, 8232);
    let np_obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.0,
        logit_mean: 2.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.5,
        future_feat_weight: 0.1,
        future_det_weight: 0.1,
        temporal_det_weight: 0.1,
        temporal_corrupt_prob: 1.0,
        context_corrupt_prob: 0.5,
        flow_straightness_weight: 0.2,
        prior_grad_scale: 0.25,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let (ol_np, _) = np_obj
        .compute_joint_step(
            &np_model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            None,
            &mut Rng::seed(8233),
        )
        .unwrap();
    assert!(ol_np.is_finite() && ol_np.straightness > 0.0);
}

fn make_cache_test_model(seed: u64, o2o_head: bool) -> FoloOmniModel {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_object_prior(true)
    .with_predictive_fusion(true)
    .with_o2o_head(o2o_head);
    let model = FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    let mut rng = Rng::seed(seed ^ 0x1357);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
            || (o2o_head && name.contains("detect_head.o2o."))
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
        }
    }
    model
}

fn assert_grads_match(model: &FoloOmniModel, g_a: &folo_core::Grads, g_b: &folo_core::Grads, label: &str) {
    for (name, p) in model.named_parameters() {
        match (g_a.get(&p), g_b.get(&p)) {
            (Some(a), Some(b)) => {
                let va = a.to_vec::<f32>().unwrap();
                let vb = b.to_vec::<f32>().unwrap();
                let max_diff = va.iter().zip(&vb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(max_diff < 1e-5, "{label}: grad `{name}` drifted by {max_diff}");
            }
            (None, None) => {}
            _ => panic!("{label}: grad presence mismatch for `{name}`"),
        }
    }
}

#[test]
fn teacher_perception_cache_guard_exact_parity_all_fraction_ratios_and_drop_cleanup() {
    let student = make_cache_test_model(7101, false);
    let teacher = make_cache_test_model(7102, false);
    teacher.eval();
    for p in teacher.parameters() {
        p.set_requires_grad(false);
    }

    let mut drng = Rng::seed(7103);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 1, 0, 3, 2], [4, 2]).unwrap();

    // Exercise equal (2 vs 2), extend (1 vs 3), and slice (3 vs 1) row counts.
    for (sc_frac, sf_frac) in [(0.5f32, 0.5f32), (0.25, 0.75), (0.75, 0.25)] {
        let obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            shortcut_consistency_weight: 0.5,
            shortcut_batch_fraction: sc_frac,
            flow_straightness_weight: 0.25,
            straightness_batch_fraction: sf_frac,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();

        let (uncached, _) = obj
            .compute_joint_step(
                &student,
                Some(&teacher),
                &x1,
                &ctx,
                &act,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(7104),
            )
            .unwrap();
        let g_uncached = uncached.total.backward().unwrap();

        let cached = {
            let _guard = TeacherPerceptionCacheGuard::enter();
            let (out, _) = obj
                .compute_joint_step(
                    &student,
                    Some(&teacher),
                    &x1,
                    &ctx,
                    &act,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &mut Rng::seed(7104),
                )
                .unwrap();
            // Straight-Flow must consume the cached teacher ctx before guard drop.
            assert_eq!(teacher_ctx_cache_debug_state(), (1, false));
            out
        };
        assert_eq!(teacher_ctx_cache_debug_state(), (0, false));
        let g_cached = cached.total.backward().unwrap();

        assert!(
            (uncached.shortcut - cached.shortcut).abs() < 1e-6
                && (uncached.straightness - cached.straightness).abs() < 1e-6
                && (uncached.total_value - cached.total_value).abs() < 1e-6,
            "sc={sc_frac} sf={sf_frac}: cached vs uncached loss drift: u={uncached:?} c={cached:?}"
        );
        assert_grads_match(&student, &g_uncached, &g_cached, &format!("sc={sc_frac} sf={sf_frac}"));
    }
}

#[test]
fn self_distillation_shortcut_and_straight_flow_o2o_cache_reuse_and_parity() {
    let mut drng = Rng::seed(7201);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 1, 0, 3, 2], [4, 2]).unwrap();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.6, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 0, cx: 0.3, cy: 0.7, w: 0.25, h: 0.25 }],
    ];

    // 1. Self-distillation (`teacher = None`) in `.train()` mode for BOTH `o2o_head = false` and
    //    `o2o_head = true` (with and without `det_loss_weight > 0`): shortcut MUST reuse
    //    `cached_student_ctx` directly without stranding an entry in `TEACHER_CTX_CACHE`.
    for o2o_head in [false, true] {
        let student = make_cache_test_model(7210 + u64::from(o2o_head), o2o_head);
        student.train();
        for (det_w, cur_boxes_opt) in [(0.0f32, None), (0.5f32, Some(boxes.as_slice()))] {
            for (sc_frac, sf_frac) in [(0.5f32, 0.25f32), (0.25, 0.75)] {
                let obj = OmniObjective::new(OmniObjectiveConfig {
                    t_zero_prob: 0.0,
                    context_noise_prob: 0.0,
                    cfg_drop_prob: 0.0,
                    det_loss_weight: det_w,
                    future_feat_weight: 0.0,
                    future_det_weight: 0.0,
                    temporal_det_weight: 0.0,
                    shortcut_consistency_weight: 0.5,
                    shortcut_batch_fraction: sc_frac,
                    flow_straightness_weight: 0.25,
                    straightness_batch_fraction: sf_frac,
                    ..OmniObjectiveConfig::default()
                })
                .unwrap();

                let (uncached, _) = obj
                    .compute_joint_step(
                        &student,
                        None,
                        &x1,
                        &ctx,
                        &act,
                        None,
                        None,
                        cur_boxes_opt,
                        None,
                        None,
                        &mut Rng::seed(7215),
                    )
                    .unwrap();
                let g_uncached = uncached.total.backward().unwrap();

                let cached = {
                    let _guard = TeacherPerceptionCacheGuard::enter();
                    let (out, _) = obj
                        .compute_joint_step(
                            &student,
                            None,
                            &x1,
                            &ctx,
                            &act,
                            None,
                            None,
                            cur_boxes_opt,
                            None,
                            None,
                            &mut Rng::seed(7215),
                        )
                        .unwrap();
                    // Check BEFORE guard drop: `cached_student_ctx` was reused so `TEACHER_CTX_CACHE`
                    // must have ZERO stranded entries while the guard is active.
                    assert_eq!(
                        teacher_ctx_cache_debug_state(),
                        (1, false),
                        "o2o={o2o_head} det_w={det_w} sc={sc_frac} sf={sf_frac}: stranded TEACHER_CTX_CACHE entry"
                    );
                    out
                };
                assert_eq!(teacher_ctx_cache_debug_state(), (0, false));
                let g_cached = cached.total.backward().unwrap();

                let label =
                    format!("self_distill train o2o={o2o_head} det_w={det_w} sc={sc_frac} sf={sf_frac}");
                assert!(
                    (uncached.shortcut - cached.shortcut).abs() < 1e-6
                        && (uncached.straightness - cached.straightness).abs() < 1e-6
                        && (uncached.total_value - cached.total_value).abs() < 1e-6,
                    "{label}: cached vs uncached drift: u={uncached:?} c={cached:?}"
                );
                assert_grads_match(&student, &g_uncached, &g_cached, &label);
            }
        }
    }

    // 2. Eval-mode `o2o_head = true` with `det_loss_weight > 0` (`saliency_is_o2m == false`):
    //    shortcut extracts & caches O2M perception ctx, Straight-Flow consumes & extends it cleanly,
    //    and cached vs uncached losses & gradients match identically.
    let eval_o2o = make_cache_test_model(7220, true);
    eval_o2o.eval();
    let obj_eval = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.5,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        shortcut_consistency_weight: 0.5,
        shortcut_batch_fraction: 0.25,
        flow_straightness_weight: 0.25,
        straightness_batch_fraction: 0.75,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let (u_eval, _) = obj_eval
        .compute_joint_step(
            &eval_o2o,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(7221),
        )
        .unwrap();
    let g_u_eval = u_eval.total.backward().unwrap();
    let c_eval = {
        let _guard = TeacherPerceptionCacheGuard::enter();
        let (out, _) = obj_eval
            .compute_joint_step(
                &eval_o2o,
                None,
                &x1,
                &ctx,
                &act,
                None,
                None,
                Some(&boxes),
                None,
                None,
                &mut Rng::seed(7221),
            )
            .unwrap();
        assert_eq!(teacher_ctx_cache_debug_state(), (1, false));
        out
    };
    assert_eq!(teacher_ctx_cache_debug_state(), (0, false));
    let g_c_eval = c_eval.total.backward().unwrap();
    assert!(
        (u_eval.shortcut - c_eval.shortcut).abs() < 1e-6
            && (u_eval.straightness - c_eval.straightness).abs() < 1e-6
            && (u_eval.total_value - c_eval.total_value).abs() < 1e-6,
        "eval o2o cached vs uncached drift: u={u_eval:?} c={c_eval:?}"
    );
    assert_grads_match(&eval_o2o, &g_u_eval, &g_c_eval, "eval o2o self_distill");
}
