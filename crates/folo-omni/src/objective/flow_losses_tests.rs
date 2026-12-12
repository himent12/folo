use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_vision::model::HeadMode;
use folo_world::WorldActionConfig;

use super::flow_losses::{
    TeacherPerceptionCacheGuard, compute_straight_flow_reference, scale_grad, scale_perception_ctx_grad,
    self_perceptual_feature_loss, straight_flow_loss, straight_flow_t_hi, teacher_ctx_cache_debug_state,
};
use super::temporal::extract_perception_and_optional_head;
use super::{OmniObjective, OmniObjectiveConfig};
use crate::config::{OmniModelConfig, OmniScale};
use crate::model::{FoloOmniModel, OmniPerceptionContext};

fn make_test_model(seed: u64, object_prior: bool, o2o_head: bool) -> FoloOmniModel {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_object_prior(object_prior)
    .with_predictive_fusion(true)
    .with_reward_done(false)
    .with_o2o_head(o2o_head);
    let m = FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    let mut rng = Rng::seed(seed ^ 0x1357);
    let _ng = no_grad();
    for (name, p) in m.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
            || (o2o_head && name.contains("detect_head.o2o."))
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
        }
    }
    m
}

fn assert_grads_match(model: &FoloOmniModel, ga: &folo_core::Grads, gb: &folo_core::Grads, label: &str) {
    for (name, p) in model.named_parameters() {
        match (ga.get(&p), gb.get(&p)) {
            (Some(a), Some(b)) => {
                let d = a
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .zip(b.to_vec::<f32>().unwrap())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-5, "{label}: grad `{name}` drifted by {d}");
            }
            (None, None) => {}
            _ => panic!("{label}: grad presence mismatch for `{name}`"),
        }
    }
}

#[test]
fn self_perceptual_grad_check_and_no_grad_scale_short_circuit() {
    let mut rng = Rng::seed(2026);
    let (p3, p4, p5) = (
        Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng),
    );
    let (q3, q4, q5) = (
        Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng),
    );
    let tw = Tensor::from_slice(&[0.25f32, 0.90], [2, 1, 1, 1]).unwrap();
    grad_check_with(
        |xs| Ok(self_perceptual_feature_loss([&xs[0], &xs[1], &xs[2]], [&q3, &q4, &q5], &tw).unwrap()),
        &[p3.clone(), p4.clone(), p5.clone()],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 17 },
    )
    .unwrap();
    for scale in [1.0f32, 1e-3, 0.0] {
        let (l3, l4, l5) = (
            p3.mul_scalar(scale).unwrap().detach().requires_grad_(),
            p4.mul_scalar(scale).unwrap().detach().requires_grad_(),
            p5.mul_scalar(scale).unwrap().detach().requires_grad_(),
        );
        let loss =
            self_perceptual_feature_loss([&l3, &l4, &l5], [&l3.detach(), &l4.detach(), &l5.detach()], &tw)
                .unwrap();
        assert_eq!(loss.item::<f32>().unwrap(), 0.0);
        let gs = loss.backward().unwrap();
        for l in [&l3, &l4, &l5] {
            assert!(gs.get(l).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
        }
    }
    let (z3, z4, z5) = (
        Tensor::zeros([2, 6, 4, 4]).requires_grad_(),
        Tensor::zeros([2, 8, 2, 2]).requires_grad_(),
        Tensor::zeros([2, 8, 1, 1]).requires_grad_(),
    );
    let zl = self_perceptual_feature_loss([&z3, &z4, &z5], [&q3, &q4, &q5], &tw).unwrap();
    assert!(zl.item::<f32>().unwrap().is_finite() && zl.item::<f32>().unwrap() > 0.0);
    let zgs = zl.backward().unwrap();
    for l in [&z3, &z4, &z5] {
        assert!(zgs.get(l).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    }

    // no_grad() short-circuit on scale_grad & scale_perception_ctx_grad.
    let leaf = p3.detach().requires_grad_();
    let ctx_ng = OmniPerceptionContext {
        n3: leaf.clone(),
        n4: leaf.clone(),
        n5: leaf.clone(),
        s3: leaf.clone(),
        s4: leaf.clone(),
        s5: leaf.clone(),
        delta_n3: leaf.clone(),
        scene_vec: leaf.clone(),
    };
    for alpha in [0.0f32, 0.25, 1.0] {
        let (y, pc) = {
            let _ng = no_grad();
            (scale_grad(&leaf, alpha).unwrap(), scale_perception_ctx_grad(&ctx_ng, alpha).unwrap())
        };
        assert!(!y.requires_grad() && !pc.n3.requires_grad() && !pc.scene_vec.requires_grad());
    }
}

#[test]
fn straight_flow_t_hi_oracle_and_teacher_o2o_safety() {
    for &(t, want) in
        &[(0.0f32, 0.25f32), (0.25, 0.50), (0.50, 0.75), (0.75, 0.875), (0.90, 0.95), (0.95, 0.975)]
    {
        let th = straight_flow_t_hi(t);
        assert!(
            (th - want).abs() < 1e-6
                && ((th - t) / (1.0 - t)) >= 0.25 - 1e-6
                && ((th - t) / (1.0 - t)) <= 0.50 + 1e-6
        );
    }
    assert!((straight_flow_t_hi(1.0) - 0.99).abs() < 1e-6 && (straight_flow_t_hi(-0.2) - 0.25).abs() < 1e-6);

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
    let (x1, z0, ctx, tau, act) = (
        Tensor::full([4, 3, 32, 32], 0.5),
        Tensor::full([4, 3, 32, 32], -0.5),
        Tensor::full([4, 6, 32, 32], 0.5),
        Tensor::zeros([4]),
        Tensor::from_vec(vec![0u32; 8], [4, 2]).unwrap(),
    );
    let oracle = compute_straight_flow_reference(
        &model,
        None,
        &x1,
        &z0,
        &ctx,
        &t_vals,
        &tau,
        &act,
        None,
        4,
        4,
        false,
        Device::Cpu,
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    let stride = 3 * 32 * 32;
    for (bi, &t) in t_vals.iter().enumerate() {
        let xt = (1.0 - t) * (-0.5) + t * 0.5;
        assert!(
            oracle[bi * stride..(bi + 1) * stride].iter().all(|&v| ((v - xt) / (1.0 - t) - 1.0).abs() < 1e-5)
        );
    }

    // Perturbed weights evaluate exact t_hi = [0.25, 0.75, 0.95, 0.975].
    let model_p = make_test_model(2029, false, false);
    let got = compute_straight_flow_reference(
        &model_p,
        None,
        &x1,
        &z0,
        &ctx,
        &t_vals,
        &tau,
        &act,
        None,
        4,
        4,
        false,
        Device::Cpu,
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    let eval_at = |ts: &[f32]| -> Vec<f32> {
        let _ng = no_grad();
        let td = Tensor::from_slice(ts, [4]).unwrap();
        let t4 = td.reshape([4, 1, 1, 1]).unwrap();
        let om = t4.rsub_scalar(1.0).unwrap();
        let xh = om.mul(&z0).unwrap().add(&t4.mul(&x1).unwrap()).unwrap();
        let v =
            model_p.predict_velocity_omni(&xh, &ctx, &td, &tau, &act, None, None, false).unwrap().velocity;
        xh.add(&om.maximum_scalar(0.05).unwrap().mul(&v).unwrap())
            .unwrap()
            .clamp(-1.0, 1.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    let want = eval_at(&[0.25, 0.75, 0.95, 0.975]);
    assert!(got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-6);

    // Separate sf_teacher uses its own perception ctx & eval-mode O2O recomputes O2M ctx.
    let (student, teacher) = (make_test_model(8221, true, false), make_test_model(8222, true, false));
    for p in teacher.parameters() {
        p.set_requires_grad(false);
    }
    let mut drng = Rng::seed(8225);
    let x1_2 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let ctx_2 = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let act_2 = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let mk_sf = |det_w: f32| {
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

    let obj = mk_sf(0.0);
    let (ol, _) = obj
        .compute_joint_step(
            &student,
            Some(&teacher),
            &x1_2,
            &ctx_2,
            &act_2,
            None,
            None,
            None,
            None,
            None,
            &mut Rng::seed(8226),
        )
        .unwrap();
    let ref_sf = |m_s: &FoloOmniModel,
                  m_t: &FoloOmniModel,
                  s_pc: &OmniPerceptionContext,
                  t_pc: &OmniPerceptionContext,
                  seed: u64| {
        let _ng = no_grad();
        let mut r = Rng::seed(seed);
        let mut u = [0.0f32; 2];
        r.fill_normal(&mut u, obj.config().logit_mean, obj.config().logit_std);
        let _ = (r.next_f32(), r.next_f32());
        let z = Tensor::randn_on([2, 3, 32, 32], 0.0, 1.0, DType::F32, Device::Cpu, &mut r).unwrap();
        let xh = z.mul_scalar(0.75).unwrap().add(&x1_2.mul_scalar(0.25).unwrap()).unwrap();
        let (t0, th) = (Tensor::zeros([2]), Tensor::full([2], 0.25));
        let xp = z
            .add(
                &m_s.predict_velocity_omni(&z, &ctx_2, &t0, &t0, &act_2, None, Some(s_pc), false)
                    .unwrap()
                    .velocity,
            )
            .unwrap();
        let vt = m_t
            .predict_velocity_omni(&xh, &ctx_2, &th, &t0, &act_2, None, Some(t_pc), false)
            .unwrap()
            .velocity;
        let xr = xh.add(&vt.mul_scalar(0.75).unwrap()).unwrap().clamp(-1.0, 1.0).unwrap();
        straight_flow_loss(&xp, &xr, &Tensor::ones([2, 1, 32, 32])).unwrap().item::<f32>().unwrap()
    };
    let (s_pc, t_pc) = {
        let _ng = no_grad();
        (
            student.extract_perception_context(&ctx_2).unwrap(),
            teacher.extract_perception_context(&ctx_2).unwrap(),
        )
    };
    assert!((ol.straightness - ref_sf(&student, &teacher, &s_pc, &t_pc, 8226)).abs() < 1e-5);
    assert!((ol.straightness - ref_sf(&student, &teacher, &s_pc, &s_pc, 8226)).abs() > 1e-4);

    let o2o_m = make_test_model(8227, true, true);
    o2o_m.eval();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
    ];
    let (ol_ev, _) = mk_sf(1.0)
        .compute_joint_step(
            &o2o_m,
            None,
            &x1_2,
            &ctx_2,
            &act_2,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(8230),
        )
        .unwrap();
    let (pc_o2o, pc_o2m) = {
        let _ng = no_grad();
        let (p, h, _) =
            extract_perception_and_optional_head(&o2o_m, &ctx_2, true, false, [32, 32], None).unwrap();
        assert_eq!(h.unwrap().mode, HeadMode::O2o);
        (p, o2o_m.extract_perception_context(&ctx_2).unwrap())
    };
    assert!((ol_ev.straightness - ref_sf(&o2o_m, &o2o_m, &pc_o2o, &pc_o2m, 8230)).abs() < 1e-5);
    assert!((ol_ev.straightness - ref_sf(&o2o_m, &o2o_m, &pc_o2o, &pc_o2o, 8230)).abs() > 1e-5);

    // object_prior=false + prior_grad_scale=0.25 + context_corrupt runs cleanly without 4-D placeholder issues.
    let np_m = make_test_model(8231, false, false);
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
            &np_m,
            None,
            &x1_2,
            &ctx_2,
            &act_2,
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

#[test]
fn teacher_perception_cache_guard_parity_and_self_distillation_o2o_cleanup() {
    let mut drng = Rng::seed(7103);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 1, 0, 3, 2], [4, 2]).unwrap();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.6, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 0, cx: 0.3, cy: 0.7, w: 0.25, h: 0.25 }],
    ];

    let check = |s: &FoloOmniModel,
                 t: Option<&FoloOmniModel>,
                 det_w: f32,
                 cb: Option<&[Vec<FrameBox>]>,
                 sc: f32,
                 sf: f32,
                 lbl: &str| {
        let obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: det_w,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            shortcut_consistency_weight: 0.5,
            shortcut_batch_fraction: sc,
            flow_straightness_weight: 0.25,
            straightness_batch_fraction: sf,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let (u, _) = obj
            .compute_joint_step(s, t, &x1, &ctx, &act, None, None, cb, None, None, &mut Rng::seed(7104))
            .unwrap();
        let gu = u.total.backward().unwrap();
        let c = {
            let _g = TeacherPerceptionCacheGuard::enter();
            let (out, _) = obj
                .compute_joint_step(s, t, &x1, &ctx, &act, None, None, cb, None, None, &mut Rng::seed(7104))
                .unwrap();
            assert_eq!(teacher_ctx_cache_debug_state(), (1, false), "{lbl}: stranded cache");
            out
        };
        assert_eq!(teacher_ctx_cache_debug_state(), (0, false));
        let gc = c.total.backward().unwrap();
        assert!(
            (u.shortcut - c.shortcut).abs() < 1e-6
                && (u.straightness - c.straightness).abs() < 1e-6
                && (u.total_value - c.total_value).abs() < 1e-6,
            "{lbl}"
        );
        assert_grads_match(s, &gu, &gc, lbl);
    };

    let (student, teacher) = (make_test_model(7101, true, false), make_test_model(7102, true, false));
    teacher.eval();
    for p in teacher.parameters() {
        p.set_requires_grad(false);
    }
    for (sc, sf) in [(0.5f32, 0.5f32), (0.25, 0.75), (0.75, 0.25)] {
        check(&student, Some(&teacher), 0.0, None, sc, sf, &format!("teacher sc={sc} sf={sf}"));
    }

    for o2o in [false, true] {
        let s = make_test_model(7210 + u64::from(o2o), true, o2o);
        s.train();
        check(&s, None, 0.5, Some(&boxes), 0.25, 0.75, &format!("self train o2o={o2o}"));
        check(&s, None, 0.0, None, 0.5, 0.25, &format!("self train nodet o2o={o2o}"));
    }
    let eval_o2o = make_test_model(7220, true, true);
    eval_o2o.eval();
    check(&eval_o2o, None, 0.5, Some(&boxes), 0.25, 0.75, "self eval o2o");
}
