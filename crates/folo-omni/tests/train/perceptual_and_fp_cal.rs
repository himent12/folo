//! Tests for:
//! 1. High-`t` (`t > 0.5`) causal `FuturePyramid` calibration (zero `x1` leakage, non-zero
//!    `future_det` & `future_adapter` gradients when `t > 0.5`, reuse vs standalone parity, mixed
//!    low-`t` + high-`t` batches), and
//! 2. Self-Perceptual multi-scale (`P3 + P4 + P5`) EMA teacher-encoder feature loss (gradient flow
//!    into `dynamics`, zero gradient pollution into `model.encoder` and EMA `teacher.encoder`,
//!    clean handling when `teacher` is `None`/aliasing/latent, config validation, BPTT + resume,
//!    and GPU F16 AMP smoke test).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::{EmaPowerConfig, ModelEma, Module};
use folo_omni::{
    FoloOmniModel, OmniLossValues, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale,
    OmniTrainConfig, OmniTrainer,
};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("out_conv.")
            || name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("fuse_out.")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
        }
    }
}

#[test]
fn high_t_future_pyramid_calibration_has_zero_x1_leakage_and_trains_future_adapter() {
    let mcfg = tiny_arena_model_cfg(2, 8).with_reward_done(false).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(701)).unwrap();
    perturb_zero_inits(&model, 702);

    let mut data_rng = Rng::seed(703);
    let x1_a = Tensor::randn([3, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let x1_b = x1_a.mul_scalar(-2.0).unwrap().add_scalar(0.6).unwrap().clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([3, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5], [3, 2]).unwrap();
    let mem = Tensor::randn([3, 8, 4, 4], 0.0, 0.3, &mut data_rng);
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.5, cy: 0.6, w: 0.25, h: 0.25 }],
    ];

    // Force ALL batch samples to high flow time `t > 0.5` (`sigmoid(3.0) ≈ 0.95`).
    let mut prev_future_det_bits = None;
    for temporal_det_weight in [0.5f32, 0.0f32] {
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
                &mut Rng::seed(704),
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
                &mut Rng::seed(704),
            )
            .unwrap();

        assert!(loss_a.is_finite() && loss_b.is_finite(), "non-finite high-t losses");
        assert!(
            loss_a.future_det > 0.0,
            "temporal_det_weight={temporal_det_weight}: high-t batch must still supervise future_det"
        );
        assert!(loss_a.future_feat > 0.0);
        // `future_det` depends ONLY on `(calibrated_fp, next_boxes)`, never on `x1`: bit-identical
        // `future_det` across wildly different `x1_a` vs `x1_b` proves zero `x1` leakage!
        assert_eq!(
            loss_a.future_det.to_bits(),
            loss_b.future_det.to_bits(),
            "temporal_det_weight={temporal_det_weight}: high-t FuturePyramid leaked x1 ({} != {})",
            loss_a.future_det,
            loss_b.future_det
        );

        // Reuse of TemporalOcclusionTraining's causal `t = 0, z0 = 0` pass must match standalone
        // high-t calibration bit-identically.
        match prev_future_det_bits {
            None => prev_future_det_bits = Some(loss_a.future_det.to_bits()),
            Some(bits) => assert_eq!(
                loss_a.future_det.to_bits(),
                bits,
                "standalone high-t calibration must match temporal-prior-reused path bit-identically"
            ),
        }

        // Verify `future_adapter.*` receives finite non-zero gradients even when ALL `t > 0.5`.
        let grads = loss_a.total.backward().unwrap();
        for name in [
            "future_adapter.proj3.conv.weight",
            "future_adapter.down4.conv.weight",
            "future_adapter.down5.conv.weight",
        ] {
            let p = model.named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
            let g = grads
                .get(&p)
                .unwrap_or_else(|| panic!("missing high-t grad for {name}"))
                .to_vec::<f32>()
                .unwrap();
            assert!(g.iter().all(|v| v.is_finite()), "non-finite high-t grad on {name}");
            assert!(g.iter().any(|v| v.abs() > 1e-7), "zero high-t grad on {name}");
        }
    }

    // Mixed batch (`low_t` + `high_t`) merging path must also be finite and differentiable.
    let mixed_obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.0,
        logit_mean: 0.0,
        logit_std: 1.5,
        context_noise_prob: 0.25,
        cfg_drop_prob: 0.1,
        future_feat_weight: 0.2,
        future_det_weight: 0.3,
        temporal_det_weight: 0.2,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let (mixed_loss, _) = mixed_obj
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
            &mut Rng::seed(705),
        )
        .unwrap();
    assert!(mixed_loss.is_finite() && mixed_loss.future_det > 0.0 && mixed_loss.future_feat > 0.0);
    let mixed_grads = mixed_loss.total.backward().unwrap();
    let fp_w = model
        .named_parameters()
        .into_iter()
        .find(|(n, _)| n == "future_adapter.proj3.conv.weight")
        .unwrap()
        .1;
    let fg = mixed_grads.get(&fp_w).expect("mixed batch future_adapter grad").to_vec::<f32>().unwrap();
    assert!(fg.iter().all(|v| v.is_finite()) && fg.iter().any(|v| v.abs() > 1e-7));
}

#[test]
fn self_perceptual_loss_flows_into_dynamics_never_encoder_and_handles_edge_cases() {
    // 1. Pure perceptual + flow isolation (`object_prior = false`, `det = 0`, `future = 0`):
    //    gradients must flow into `student.dynamics.*` and NEVER into `student.encoder.*` or `ema.*`.
    let mcfg = tiny_arena_model_cfg(2, 0).with_object_prior(false).with_reward_done(false);
    let student = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(711)).unwrap();
    perturb_zero_inits(&student, 712);
    let ema_shadow = student.clone_weights().unwrap();
    let ema = ModelEma::with_power(ema_shadow, &student, EmaPowerConfig::new(0.0)).unwrap();

    let mut data_rng = Rng::seed(713);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.6, cy: 0.55, w: 0.25, h: 0.25 }],
    ];

    let perc_only = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.5,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        obj_flow_weight: 0.0,
        det_loss_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        perceptual_loss_weight: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();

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
    assert!(ol.is_finite(), "perceptual loss must be finite: {ol:?}");
    assert!(ol.perceptual > 0.0, "expected positive perceptual loss, got {}", ol.perceptual);
    assert!(
        (ol.total_value - (ol.flow + 0.5 * ol.perceptual)).abs() < 1e-5,
        "total ({}) != flow ({}) + 0.5 * perceptual ({})",
        ol.total_value,
        ol.flow,
        ol.perceptual
    );

    let grads = ol.total.backward().unwrap();
    for dyn_name in ["dynamics.out_conv.weight", "dynamics.in_conv.weight"] {
        let p = student.named_parameters().into_iter().find(|(n, _)| n == dyn_name).unwrap().1;
        let g =
            grads.get(&p).unwrap_or_else(|| panic!("missing grad on {dyn_name}")).to_vec::<f32>().unwrap();
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-7));
    }
    for (name, p) in student.named_parameters() {
        if name.starts_with("encoder.") {
            assert!(
                grads.get(&p).is_none(),
                "student encoder param `{name}` must receive ZERO gradient from perceptual loss"
            );
        }
    }
    for (name, tp) in ema.module().named_parameters() {
        assert!(grads.get(&tp).is_none(), "frozen EMA teacher param `{name}` must receive ZERO gradient");
    }

    // 2. With `det_loss_weight > 0` (and `object_prior = false`), turning `perceptual_loss_weight`
    //    from `0.0` to `0.5` must leave EVERY `student.encoder.*` gradient bit-identical while
    //    changing `student.dynamics.out_conv.weight` gradient!
    let make_det_obj = |pw: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            obj_flow_weight: 0.0,
            det_loss_weight: 0.25,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            perceptual_loss_weight: pw,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
    };
    let (l0, _) = make_det_obj(0.0)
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
    let (l1, _) = make_det_obj(0.5)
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
    assert_eq!(l0.perceptual, 0.0);
    assert!(l1.perceptual > 0.0);
    let g0 = l0.total.backward().unwrap();
    let g1 = l1.total.backward().unwrap();
    for (name, p) in student.named_parameters() {
        if name.starts_with("encoder.") {
            let v0: Vec<u32> =
                g0.get(&p).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            let v1: Vec<u32> =
                g1.get(&p).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(v0, v1, "perceptual loss polluted student encoder param `{name}`");
        }
    }
    let out_w =
        student.named_parameters().into_iter().find(|(n, _)| n == "dynamics.out_conv.weight").unwrap().1;
    let d0 = g0.get(&out_w).unwrap().to_vec::<f32>().unwrap();
    let d1 = g1.get(&out_w).unwrap().to_vec::<f32>().unwrap();
    let max_delta = d0.iter().zip(&d1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_delta > 1e-5, "expected perceptual loss to change dynamics grad, max_delta={max_delta}");

    // 3. `teacher = None` and self-aliasing `teacher = Some(&student)` skip cleanly without
    //    updating `student.encoder` params.
    for teacher_opt in [None, Some(&student)] {
        let (l_skip, _) = perc_only
            .compute_joint_step(
                &student,
                teacher_opt,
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
        assert!(l_skip.is_finite());
        assert_eq!(l_skip.perceptual, 0.0);
        let gs = l_skip.total.backward().unwrap();
        for (name, p) in student.named_parameters() {
            if name.starts_with("encoder.") {
                assert!(gs.get(&p).is_none(), "skipped perceptual must not touch `{name}`");
            }
        }
    }

    // 4. Latent-space models skip perceptual loss cleanly (`perceptual == 0.0`).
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
    let lat_model = FoloOmniModel::new(lat_cfg.clone(), &mut Rng::seed(717)).unwrap();
    let lat_teacher = FoloOmniModel::new(lat_cfg, &mut Rng::seed(718)).unwrap();
    let lat_x1 = Tensor::randn([1, 4, 32, 32], 0.0, 0.5, &mut data_rng);
    let lat_ctx = Tensor::randn([1, 8, 32, 32], 0.0, 0.5, &mut data_rng);
    let lat_act = Tensor::from_vec(vec![0u32, 1], [1, 2]).unwrap();
    let (lat_loss, _) = perc_only
        .compute_joint_step(
            &lat_model,
            Some(&lat_teacher),
            &lat_x1,
            &lat_ctx,
            &lat_act,
            None,
            None,
            None,
            None,
            None,
            &mut Rng::seed(719),
        )
        .unwrap();
    assert!(lat_loss.is_finite());
    assert_eq!(lat_loss.perceptual, 0.0);

    // 5. Incompatible teacher latent_channels fails cleanly with Invalid error.
    assert!(
        perc_only
            .compute_joint_step(
                &student,
                Some(&lat_teacher),
                &x1,
                &ctx,
                &act,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(720),
            )
            .is_err()
    );

    // 6. Unfrozen raw teacher (e.g. `student.clone_weights()` without freezing encoder params)
    //    must be rejected upfront; freezing `teacher.encoder` parameters succeeds with ZERO teacher grads.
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
                &mut Rng::seed(721),
            )
            .is_err(),
        "unfrozen raw teacher must be rejected so backward never computes teacher weight gradients"
    );
    for p in raw_teacher.encoder.parameters() {
        p.set_requires_grad(false);
    }
    let (l_frozen, _) = perc_only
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
            &mut Rng::seed(721),
        )
        .unwrap();
    assert!(l_frozen.is_finite() && l_frozen.perceptual > 0.0);
    let g_frozen = l_frozen.total.backward().unwrap();
    for (name, tp) in raw_teacher.named_parameters() {
        assert!(g_frozen.get(&tp).is_none(), "frozen raw teacher param `{name}` must receive zero gradients");
    }

    // 7. Activation checkpointing (`grad_checkpoint = true`) on `ModelEma` teacher works cleanly
    //    both with `object_prior = false` and `object_prior = true`.
    for object_prior in [false, true] {
        let ckpt_cfg = tiny_arena_model_cfg(2, 0)
            .with_object_prior(object_prior)
            .with_reward_done(false)
            .with_grad_checkpoint(true);
        let ckpt_student =
            FoloOmniModel::new(ckpt_cfg, &mut Rng::seed(722 + u64::from(object_prior))).unwrap();
        perturb_zero_inits(&ckpt_student, 724 + u64::from(object_prior));
        let ckpt_ema = ModelEma::with_power(
            ckpt_student.clone_weights().unwrap(),
            &ckpt_student,
            EmaPowerConfig::new(0.0),
        )
        .unwrap();
        let (l_ckpt, _) = perc_only
            .compute_joint_step(
                &ckpt_student,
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
        assert!(l_ckpt.is_finite() && l_ckpt.perceptual > 0.0);
        let g_ckpt = l_ckpt.total.backward().unwrap();
        let dyn_w = ckpt_student
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n == "dynamics.out_conv.weight")
            .unwrap()
            .1;
        let gd = g_ckpt.get(&dyn_w).expect("ckpt dynamics grad").to_vec::<f32>().unwrap();
        assert!(gd.iter().all(|v| v.is_finite()) && gd.iter().any(|v| v.abs() > 1e-7));
        for (name, tp) in ckpt_ema.module().named_parameters() {
            assert!(g_ckpt.get(&tp).is_none(), "ckpt EMA teacher param `{name}` must receive zero gradients");
        }
        if !object_prior {
            for (name, p) in ckpt_student.named_parameters() {
                if name.starts_with("encoder.") {
                    assert!(
                        g_ckpt.get(&p).is_none(),
                        "ckpt student encoder `{name}` must receive zero gradients"
                    );
                }
            }
        }
    }
}

#[test]
fn perceptual_config_validation_trainer_bptt_and_bit_exact_resume() {
    // 1. OmniObjectiveConfig validation & serde backward compatibility.
    let ocfg = OmniObjectiveConfig::default();
    assert_eq!(ocfg.perceptual_loss_weight, 0.0);
    for bad in [-0.1f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut c = ocfg.clone();
        c.perceptual_loss_weight = bad;
        assert!(c.validate().is_err(), "expected validation error for perceptual_loss_weight={bad}");
    }
    let mut ok_cfg = ocfg.clone();
    ok_cfg.perceptual_loss_weight = 0.25;
    ok_cfg.validate().unwrap();
    let back: OmniObjectiveConfig = serde_json::from_str(&serde_json::to_string(&ok_cfg).unwrap()).unwrap();
    assert_eq!(back, ok_cfg);

    // Legacy JSON without `perceptual_loss_weight` or `perceptual` deserializes cleanly to 0.0.
    let legacy_obj: OmniObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy_obj.perceptual_loss_weight, 0.0);
    let legacy_vals: OmniLossValues = serde_json::from_str(
        r#"{"total":1.0,"flow":0.5,"det":0.1,"future_feat":0.1,"future_det":0.1,"temporal_det":0.1,"shortcut":0.0,"reward":0.05,"done":0.05}"#,
    )
    .unwrap();
    assert_eq!(legacy_vals.perceptual, 0.0);

    // 2. OmniTrainConfig validation requires `use_ema = true` for pixel-space world modes when
    //    `perceptual_loss_weight > 0.0`.
    let mcfg = tiny_arena_model_cfg(2, 8);
    for mode in [OmniTrainMode::Joint, OmniTrainMode::WorldSelfSupervised] {
        let mut bad_t = OmniTrainConfig {
            mode,
            use_ema: false,
            objective: OmniObjectiveConfig { perceptual_loss_weight: 0.1, ..OmniObjectiveConfig::default() },
            ..OmniTrainConfig::default()
        };
        assert!(bad_t.validate(&mcfg).is_err(), "{mode:?} with perceptual > 0 and use_ema = false must fail");
        bad_t.use_ema = true;
        bad_t.validate(&mcfg).unwrap();
    }
    let vis_ok = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        use_ema: false,
        objective: OmniObjectiveConfig { perceptual_loss_weight: 0.1, ..OmniObjectiveConfig::default() },
        ..OmniTrainConfig::default()
    };
    vis_ok.validate(&mcfg).unwrap();

    // 3. End-to-end OmniTrainer BPTT + EMA teacher + perceptual loss + bit-exact CPU resume.
    let ds_dir = TestDir::new("omni-perc-resume-ds");
    let run_a_dir = TestDir::new("omni-perc-resume-a");
    let run_b_dir = TestDir::new("omni-perc-resume-b");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 731);

    let make_cfg = || OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 1e-2,
        warmup_epochs: 0.5,
        lr_min_ratio: 0.2,
        grad_clip: 2.0,
        use_ema: true,
        amp: false,
        bptt_steps: 2,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 0,
        seed: 732,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.2,
            logit_mean: 0.0,
            logit_std: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            perceptual_loss_weight: 0.2,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let model_a = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(733)).unwrap();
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
    assert!(
        sum_a.final_train_loss.perceptual > 0.0,
        "expected positive perceptual loss in OmniTrainer, got {}",
        sum_a.final_train_loss.perceptual
    );

    let model_b = FoloOmniModel::new(mcfg, &mut Rng::seed(733)).unwrap();
    let mut trainer_b1 = OmniTrainer::new_world(
        model_b,
        train_ds.clone(),
        None,
        make_cfg(),
        Some(run_b_dir.path().to_path_buf()),
    )
    .unwrap();
    let stop_after_1 = Arc::new(AtomicBool::new(false));
    let stop_c = stop_after_1.clone();
    let mut cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == 1 {
            stop_c.store(true, Ordering::Release);
        }
    };
    let sum_b1 = trainer_b1.run(Some(stop_after_1), Some(&mut cb)).unwrap();
    assert!(sum_b1.stopped && sum_b1.epochs_completed == 1);
    drop(trainer_b1);

    let ckpt = run_b_dir.path().join("weights").join("last.folo");
    let mut trainer_b2 =
        OmniTrainer::resume(&ckpt, train_ds, None, Some(run_b_dir.path().to_path_buf())).unwrap();
    let sum_b2 = trainer_b2.run(None, None).unwrap();
    assert_eq!(sum_a.final_train_loss.total.to_bits(), sum_b2.final_train_loss.total.to_bits());
    assert_eq!(sum_a.final_train_loss.perceptual.to_bits(), sum_b2.final_train_loss.perceptual.to_bits());
    assert_eq!(sum_a.final_train_loss.future_det.to_bits(), sum_b2.final_train_loss.future_det.to_bits());
}

#[test]
fn gpu_f16_amp_perceptual_and_high_t_calibration_smoke() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        eprintln!("skipping gpu_f16_amp_perceptual_and_high_t_calibration_smoke: no GPU context");
        return;
    };
    if ctx.summary().device_type == "Cpu" || !ctx.caps().shader_f16 {
        eprintln!(
            "skipping gpu_f16_amp_perceptual_and_high_t_calibration_smoke: device_type={}, shader_f16={}",
            ctx.summary().device_type,
            ctx.caps().shader_f16
        );
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        eprintln!("skipping gpu_f16_amp_perceptual_and_high_t_calibration_smoke: folo_gpu::init failed");
        return;
    };

    let ds_dir = TestDir::new("omni-gpu-perc-amp-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 741);
    let mcfg = tiny_arena_model_cfg(2, 8);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(742)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        warmup_epochs: 0.5,
        grad_clip: 5.0,
        use_ema: true,
        amp: true,
        bptt_steps: 2,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 0,
        seed: 743,
        device: gpu_dev,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.15,
            logit_mean: 0.4, // ensures BOTH low-t and high-t rows inside every AMP microbatch
            logit_std: 1.0,
            perceptual_loss_weight: 0.2,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, train_ds, None, cfg, None).unwrap();
    let summary = trainer.run(None, None).unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(summary.steps_completed > 0);
    assert!(
        summary.final_train_loss.is_finite(),
        "GPU F16 AMP perceptual + high-t calibration produced non-finite loss: {:?}",
        summary.final_train_loss
    );
    assert!(summary.final_train_loss.perceptual > 0.0);
    assert!(summary.final_train_loss.future_det > 0.0);
    assert!(summary.final_train_loss.future_feat > 0.0);
}
