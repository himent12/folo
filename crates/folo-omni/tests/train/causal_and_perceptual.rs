//! Causal high-`t` FuturePyramid calibration, zero-`x1` leakage under context corruption,
//! self-perceptual loss gradient isolation, and `prior_grad_scale` exact scaling tests.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::{EmaPowerConfig, ModelEma, Module};
use folo_omni::objective::{scale_grad, scale_perception_ctx_grad};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale};
use folo_world::WorldActionConfig;

use crate::common::assert_bits_eq;
use crate::{find_param, perturb_zero_inits, tiny_arena_model_cfg};

fn mk_box(class_id: u32, cx: f32, cy: f32, w: f32, h: f32) -> FrameBox {
    FrameBox { class_id, cx, cy, w, h }
}

fn assert_grad_nonzero(grads: &folo_core::Grads, p: &Tensor, min_abs: f32, label: &str) {
    let g = grads.get(p).unwrap_or_else(|| panic!("missing grad on {label}")).to_vec::<f32>().unwrap();
    assert!(g.iter().all(|v| v.is_finite()), "non-finite grad on {label}");
    assert!(g.iter().any(|v| v.abs() > min_abs), "zero grad on {label}");
}

#[test]
fn causal_priors_high_t_calibration_and_context_corrupt_have_zero_x1_leakage() {
    let mcfg = tiny_arena_model_cfg(2, 8).with_reward_done(false).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(701)).unwrap();
    perturb_zero_inits(&model, 702);

    let mut rng = Rng::seed(703);
    let x1_a = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let x1_b = x1_a.mul_scalar(-2.0).unwrap().add_scalar(0.6).unwrap().clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let mem = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut rng);
    let boxes = vec![
        vec![mk_box(0, 0.4, 0.4, 0.25, 0.25)],
        vec![mk_box(1, 0.6, 0.5, 0.25, 0.25)],
        vec![mk_box(2, 0.3, 0.7, 0.20, 0.20)],
        vec![mk_box(3, 0.7, 0.3, 0.22, 0.22)],
    ];

    // 1. High-t (t > 0.5) FuturePyramid calibration: zero x1 leakage, reuse vs standalone bit-identity,
    //    and non-zero future_adapter grads.
    let mut prev_bits = None;
    for temporal_det_weight in [0.5f32, 0.0] {
        let obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.0,
            logit_mean: 3.0,
            logit_std: 0.01,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.25,
            future_det_weight: 0.5,
            temporal_corrupt_prob: 0.5,
            temporal_det_weight,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let (la, _) = obj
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
                &mut Rng::seed(704),
            )
            .unwrap();
        let (lb, _) = obj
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
                &mut Rng::seed(704),
            )
            .unwrap();
        assert!(la.is_finite() && la.future_det > 0.0 && la.future_feat > 0.0);
        assert_eq!(la.future_det.to_bits(), lb.future_det.to_bits(), "high-t FuturePyramid leaked x1");
        if let Some(prev) = prev_bits {
            assert_eq!(la.future_det.to_bits(), prev, "reuse vs standalone high-t calibration mismatch");
        }
        prev_bits = Some(la.future_det.to_bits());
        let grads = la.total.backward().unwrap();
        for name in [
            "future_adapter.proj3.conv.weight",
            "future_adapter.down4.conv.weight",
            "future_adapter.down5.conv.weight",
        ] {
            assert_grad_nonzero(&grads, &find_param(&model, name), 1e-7, name);
        }
    }

    // 2. Causal temporal_prior across t_zero_prob in {0.0, 1.0} and context_corrupt_prob in {0.0, 0.5, 1.0}:
    //    strictly detached, zero x1 leakage, t_zero=0 matches t_zero=1, and subset context_corrupt matches ref.
    let mut clean_f3_t0 = None;
    for t_zero_prob in [0.0f32, 1.0] {
        let mk = |ctx_corr: f32, temp_w: f32| {
            OmniObjective::new(OmniObjectiveConfig {
                t_zero_prob,
                logit_mean: 0.0,
                logit_std: 1.0,
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                future_feat_weight: 0.25,
                future_det_weight: 0.25,
                temporal_corrupt_prob: 1.0,
                context_corrupt_prob: ctx_corr,
                temporal_det_weight: temp_w,
                ..OmniObjectiveConfig::default()
            })
            .unwrap()
        };
        let (l_ref, _) = mk(0.0, 0.0)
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
        let (l_s, _) = mk(0.0, 0.5)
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
        let (l_m_a, _) = mk(1.0, 0.5)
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
        let (l_m_b, _) = mk(1.0, 0.5)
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
        let (l_p, _) = mk(0.5, 0.5)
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
        assert!(
            (l_p.future_feat - l_ref.future_feat).abs() < 1e-5
                && (l_p.future_det - l_ref.future_det).abs() < 1e-5
        );
        let (pa, pb, ps) =
            (l_m_a.temporal_prior.unwrap(), l_m_b.temporal_prior.unwrap(), l_s.temporal_prior.unwrap());
        for (ta, tb, ts) in [(&pa.f3, &pb.f3, &ps.f3), (&pa.f4, &pb.f4, &ps.f4), (&pa.f5, &pb.f5, &ps.f5)] {
            assert!(!ta.requires_grad() && !tb.requires_grad());
            assert_bits_eq(ta, tb, "causal temporal prior leaked x1");
            assert_ne!(
                ta.to_vec::<f32>().unwrap(),
                ts.to_vec::<f32>().unwrap(),
                "context_corrupt=1 must perturb prior"
            );
        }
        if let Some(prev) = clean_f3_t0.as_ref() {
            assert_bits_eq(prev, &ps.f3, "t_zero=1.0 must emit identical z0=0 prior as t_zero=0.0");
        }
        clean_f3_t0 = Some(ps.f3);
    }
}

#[test]
fn self_perceptual_loss_isolation_and_prior_grad_scale_exactness() {
    let mut rng = Rng::seed(713);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let boxes = vec![vec![mk_box(0, 0.4, 0.4, 0.25, 0.25)], vec![mk_box(2, 0.6, 0.55, 0.25, 0.25)]];

    // 1. Self-perceptual isolation: flows into dynamics, zero grad on student.encoder & ema teacher;
    //    turning perceptual 0 -> 0.5 leaves student.encoder det grads bit-identical; handles None/self/latent/unfrozen/grad_checkpoint.
    let mcfg = tiny_arena_model_cfg(2, 0).with_object_prior(false).with_reward_done(false);
    let student = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(711)).unwrap();
    perturb_zero_inits(&student, 712);
    let ema =
        ModelEma::with_power(student.clone_weights().unwrap(), &student, EmaPowerConfig::new(0.0)).unwrap();

    let mk_p = |det_w: f32, perc_w: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            obj_flow_weight: 0.0,
            det_loss_weight: det_w,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            perceptual_loss_weight: perc_w,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
    };
    let perc_only = mk_p(0.0, 0.5);
    let (ol, _) = perc_only
        .compute_joint_step(
            &student,
            Some(ema.module()),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            None,
            None,
            &mut Rng::seed(714),
        )
        .unwrap();
    assert!(
        ol.is_finite()
            && ol.perceptual > 0.0
            && (ol.total_value - (ol.flow + 0.5 * ol.perceptual)).abs() < 1e-5
    );
    let grads = ol.total.backward().unwrap();
    assert_grad_nonzero(
        &grads,
        &find_param(&student, "dynamics.out_conv.weight"),
        1e-7,
        "dynamics.out_conv.weight",
    );
    for (n, p) in student.named_parameters() {
        if n.starts_with("encoder.") {
            assert!(grads.get(&p).is_none(), "student encoder `{n}` leaked perceptual grad");
        }
    }
    for (n, tp) in ema.module().named_parameters() {
        assert!(grads.get(&tp).is_none(), "EMA teacher `{n}` leaked grad");
    }

    let (l0, _) = mk_p(0.25, 0.0)
        .compute_joint_step(
            &student,
            Some(ema.module()),
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(715),
        )
        .unwrap();
    let (l1, _) = mk_p(0.25, 0.5)
        .compute_joint_step(
            &student,
            Some(ema.module()),
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(715),
        )
        .unwrap();
    let (g0, g1) = (l0.total.backward().unwrap(), l1.total.backward().unwrap());
    for (n, p) in student.named_parameters() {
        if n.starts_with("encoder.") {
            assert_bits_eq(g0.get(&p).unwrap(), g1.get(&p).unwrap(), &format!("encoder `{n}` polluted"));
        }
    }
    let out_w = find_param(&student, "dynamics.out_conv.weight");
    assert!(
        crate::common::max_abs_diff(
            &crate::common::to_cpu_f32(g0.get(&out_w).unwrap()),
            &crate::common::to_cpu_f32(g1.get(&out_w).unwrap())
        ) > 1e-5
    );

    for t_opt in [None, Some(&student)] {
        let (ls, _) = perc_only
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
                &mut Rng::seed(716),
            )
            .unwrap();
        assert_eq!(ls.perceptual, 0.0);
    }
    let raw_teacher = student.clone_weights().unwrap();
    assert!(
        perc_only
            .compute_joint_step(
                &student,
                Some(&raw_teacher),
                &x1,
                &ctx,
                &act,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(721)
            )
            .is_err()
    );
    let lat_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent(4, 4)
    .with_object_prior(false)
    .with_reward_done(false);
    let lat_m = FoloOmniModel::new(lat_cfg.clone(), &mut Rng::seed(717)).unwrap();
    let lat_t = FoloOmniModel::new(lat_cfg, &mut Rng::seed(718)).unwrap();
    assert!(
        perc_only
            .compute_joint_step(
                &student,
                Some(&lat_t),
                &x1,
                &ctx,
                &act,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(720)
            )
            .is_err()
    );
    let (lat_l, _) = perc_only
        .compute_joint_step(
            &lat_m,
            Some(&lat_t),
            &Tensor::randn([1, 4, 32, 32], 0.0, 0.5, &mut rng),
            &Tensor::randn([1, 8, 32, 32], 0.0, 0.5, &mut rng),
            &Tensor::from_vec(vec![0u32, 1], [1, 2]).unwrap(),
            None,
            None,
            None,
            None,
            None,
            &mut Rng::seed(719),
        )
        .unwrap();
    assert_eq!(lat_l.perceptual, 0.0);

    // grad_checkpoint = true with EMA teacher.
    let ckpt_s = FoloOmniModel::new(mcfg.with_grad_checkpoint(true), &mut Rng::seed(722)).unwrap();
    perturb_zero_inits(&ckpt_s, 724);
    let ckpt_ema =
        ModelEma::with_power(ckpt_s.clone_weights().unwrap(), &ckpt_s, EmaPowerConfig::new(0.0)).unwrap();
    let (lc, _) = perc_only
        .compute_joint_step(
            &ckpt_s,
            Some(ckpt_ema.module()),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            None,
            None,
            &mut Rng::seed(726),
        )
        .unwrap();
    assert!(lc.is_finite() && lc.perceptual > 0.0);
    let gc = lc.total.backward().unwrap();
    assert_grad_nonzero(&gc, &find_param(&ckpt_s, "dynamics.out_conv.weight"), 1e-7, "ckpt dynamics");

    // 2. scale_grad & prior_grad_scale exact forward bit-identity and backward scaling.
    let shape = [2, 2, 2, 2];
    let x = Tensor::randn(shape, 0.0, 0.7, &mut rng);
    let w = Tensor::randn(shape, 0.0, 0.7, &mut rng);
    let eval_f = |t: &Tensor| t.mul(&w).unwrap().square().unwrap().sum_all().unwrap();
    let xv = x.to_vec::<f32>().unwrap();
    let num_g: Vec<f32> = {
        let _ng = no_grad();
        (0..xv.len())
            .map(|i| {
                let (mut xp, mut xm) = (xv.clone(), xv.clone());
                xp[i] += 5e-3;
                xm[i] -= 5e-3;
                (eval_f(&Tensor::from_vec(xp, shape).unwrap()).item::<f32>().unwrap()
                    - eval_f(&Tensor::from_vec(xm, shape).unwrap()).item::<f32>().unwrap())
                    / 1e-2
            })
            .collect()
    };
    for alpha in [0.0f32, 0.25, 1.0] {
        let leaf = x.detach().requires_grad_();
        let sc = scale_grad(&leaf, alpha).unwrap();
        assert_bits_eq(&x, &sc, "scale_grad forward identity");
        let loss = eval_f(&sc);
        if alpha == 0.0 {
            assert!(!sc.requires_grad() && !loss.requires_grad());
        } else {
            let ag = loss.backward().unwrap().get(&leaf).unwrap().to_vec::<f32>().unwrap();
            for (&a, &n) in ag.iter().zip(&num_g) {
                let exp = alpha * n;
                assert!((a - exp).abs() <= 1e-4 + 1e-3 * exp.abs());
            }
        }
    }

    let op_model = FoloOmniModel::new(
        tiny_arena_model_cfg(2, 0).with_object_prior(true).with_reward_done(false),
        &mut Rng::seed(8303),
    )
    .unwrap();
    perturb_zero_inits(&op_model, 8304);
    let raw_pctx = op_model.extract_perception_context(&ctx).unwrap();
    assert_bits_eq(&raw_pctx.n3, &scale_perception_ctx_grad(&raw_pctx, 0.25).unwrap().n3, "scale_pctx");
    let run_alpha = |alpha: f32| {
        let (l, _) = OmniObjective::new(OmniObjectiveConfig {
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
        .unwrap()
        .compute_joint_step(&op_model, None, &x1, &ctx, &act, None, None, None, None, None, &mut Rng::seed(5))
        .unwrap();
        let g = l.total.backward().unwrap();
        (l.flow, g)
    };
    let ((f1, g1), (f25, g25), (f0, g0)) = (run_alpha(1.0), run_alpha(0.25), run_alpha(0.0));
    assert_eq!(f1.to_bits(), f25.to_bits());
    assert_eq!(f1.to_bits(), f0.to_bits());
    let dw = find_param(&op_model, "dynamics.out_conv.weight");
    assert_bits_eq(g1.get(&dw).unwrap(), g25.get(&dw).unwrap(), "dyn alpha=0.25");
    assert_bits_eq(g1.get(&dw).unwrap(), g0.get(&dw).unwrap(), "dyn alpha=0.0");
    for name in ["encoder.stem_conv.conv.weight", "neck.out3_proj.conv.weight"] {
        let p = find_param(&op_model, name);
        let (v1, v25) =
            (g1.get(&p).unwrap().to_vec::<f32>().unwrap(), g25.get(&p).unwrap().to_vec::<f32>().unwrap());
        assert!(v1.iter().any(|v| v.abs() > 1e-6));
        for (&a, &b) in v1.iter().zip(&v25) {
            assert!((b - 0.25 * a).abs() <= 1e-5 + 1e-4 * a.abs());
        }
        assert!(g0.get(&p).is_none());
    }
}
