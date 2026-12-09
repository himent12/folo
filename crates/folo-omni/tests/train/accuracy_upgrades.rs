//! Integration tests for PR 2 accuracy upgrades:
//! - V-JEPA directional cosine `grad_check`, zero-norm safety, and EMA target network (plus
//!   teacher encoder reuse when perceptual loss is also active).
//! - Motion-Aware + Object-Aware flow weight `mean_all(W) == 1.0` invariant and `grad_check`.
//! - Multi-frame `context_corrupt_prob` determinism and strict zero-`x1`-leakage verification.
//! - `freeze_encoder_epochs` bitwise weight immutability + `encoder_lr_scale` / `dynamics_lr_scale`
//!   optimizer parameter groups (both `AdamW` and `MuSgd`) and checkpoint resume compatibility.
//! - Interleaved `OmniTrainer::with_aux_vision_dataset` multi-dataset Vision + World co-training.
//! - Zero-extra-forward `val_map50` reporting and `OmniBestMetric::JointComposite` best selection.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::FrameBox;
use folo_data::{AugmentConfig, ImageFormat, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, FuturePyramid, OmniBestMetric, OmniModelConfig, OmniNeckFeatures, OmniObjective,
    OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer, build_motion_salience_map,
    build_object_weight_map, build_pseudo_saliency_weight_map, combine_object_and_motion_weight_map,
    jepa_future_feat_loss,
};
use folo_test_support::TestDir;
use folo_world::{WorldActionConfig, WorldOptimizerChoice};

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("out_conv.") || name.contains("spatial_proj.") || name.contains("cond_fc2.") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
        }
    }
}

fn freeze_model(model: &FoloOmniModel) {
    for p in model.parameters() {
        p.set_requires_grad(false);
    }
}

#[test]
fn jepa_cosine_loss_grad_check_identity_zero_safety_and_ema_target() {
    let mut rng = Rng::seed(3101);
    let f3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng);
    let f4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng);
    let f5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng);
    let n3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng);
    let n4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng);
    let n5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng);
    let w4d = Tensor::from_slice(&[0.5f32, 0.9], [2, 1, 1, 1]).unwrap();
    let target = OmniNeckFeatures { n3: n3.clone(), n4: n4.clone(), n5: n5.clone() };

    // 1. Finite-difference gradient check with directional cosine term active.
    grad_check_with(
        |xs| {
            let pred = FuturePyramid { f3: xs[0].clone(), f4: xs[1].clone(), f5: xs[2].clone() };
            Ok(jepa_future_feat_loss(&pred, &target, &w4d, 0.5).unwrap())
        },
        &[f3.clone(), f4.clone(), f5.clone()],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 19 },
    )
    .unwrap();

    // 2. Exact 0.0 loss & exact 0.0 finite grad for identical vectors at ordinary, near-zero, and zero norms.
    for scale in [1.0f32, 1e-3, 0.0] {
        let l3 = f3.mul_scalar(scale).unwrap().detach().requires_grad_();
        let l4 = f4.mul_scalar(scale).unwrap().detach().requires_grad_();
        let l5 = f5.mul_scalar(scale).unwrap().detach().requires_grad_();
        let pred = FuturePyramid { f3: l3.clone(), f4: l4.clone(), f5: l5.clone() };
        let tgt = OmniNeckFeatures { n3: l3.detach(), n4: l4.detach(), n5: l5.detach() };
        let loss = jepa_future_feat_loss(&pred, &tgt, &w4d, 0.75).unwrap();
        assert_eq!(
            loss.item::<f32>().unwrap(),
            0.0,
            "scale={scale}: identical JEPA must have exact 0.0 loss"
        );
        let grads = loss.backward().unwrap();
        for (name, leaf) in [("f3", &l3), ("f4", &l4), ("f5", &l5)] {
            let g = grads.get(leaf).expect("grad present").to_vec::<f32>().unwrap();
            assert!(
                g.iter().all(|&v| v.is_finite() && v == 0.0),
                "scale={scale}: identical {name} must have exact 0.0 finite grad"
            );
        }
    }

    // 3. End-to-end V-JEPA EMA teacher target (with & without perceptual teacher encoder reuse).
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let student = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(3102)).unwrap();
    let teacher = FoloOmniModel::new(mcfg, &mut Rng::seed(3103)).unwrap();
    perturb_zero_inits(&student, 3104);
    freeze_model(&teacher);

    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();

    let obj_student_tgt = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 1.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        future_feat_weight: 0.5,
        jepa_cosine_weight: 0.5,
        jepa_use_ema_target: false,
        perceptual_loss_weight: 0.0,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let obj_ema_tgt = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 1.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        future_feat_weight: 0.5,
        jepa_cosine_weight: 0.5,
        jepa_use_ema_target: true,
        perceptual_loss_weight: 0.0,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let obj_ema_reused = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 1.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        future_feat_weight: 0.5,
        jepa_cosine_weight: 0.5,
        jepa_use_ema_target: true,
        perceptual_loss_weight: 0.1,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();

    let (l_stu, _) = obj_student_tgt
        .compute_world_self_supervised_step(
            &student,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            &mut Rng::seed(77),
        )
        .unwrap();
    let (l_ema, _) = obj_ema_tgt
        .compute_world_self_supervised_step(
            &student,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            &mut Rng::seed(77),
        )
        .unwrap();
    let (l_reuse, _) = obj_ema_reused
        .compute_world_self_supervised_step(
            &student,
            Some(&teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            None,
            &mut Rng::seed(77),
        )
        .unwrap();

    assert!(l_stu.is_finite() && l_ema.is_finite() && l_reuse.is_finite());
    assert!(l_ema.future_feat > 0.0 && l_reuse.perceptual > 0.0);
    assert!(
        (l_stu.future_feat - l_ema.future_feat).abs() > 1e-5,
        "EMA target JEPA ({}) should differ from student target JEPA ({}) when teacher != student",
        l_ema.future_feat,
        l_stu.future_feat
    );
    assert!(
        (l_ema.future_feat - l_reuse.future_feat).abs() < 1e-6,
        "Reusing teacher.encoder(&x1) from perceptual pass must match standalone EMA JEPA bit-closely ({} vs {})",
        l_ema.future_feat,
        l_reuse.future_feat
    );
    let grads = l_reuse.total.backward().unwrap();
    for (name, tp) in teacher.named_parameters() {
        assert!(grads.get(&tp).is_none(), "frozen EMA teacher param `{name}` must receive zero gradients");
    }
}

#[test]
fn motion_aware_flow_weight_mean_one_and_grad_check() {
    let (b, c, h, w) = (2usize, 3usize, 32usize, 32usize);
    let c_last = Tensor::zeros([b, c, h, w]);
    // Static frame -> exact 0.0 motion salience everywhere.
    let sal_static = build_motion_salience_map(&c_last, &c_last).unwrap();
    assert!(!sal_static.requires_grad(), "motion salience must be detached");
    assert!(sal_static.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    // Place a moving 4x4 ball patch in sample 0 at [12..16, 12..16].
    let mut x1_buf = vec![0.0f32; b * c * h * w];
    for ch in 0..c {
        for py in 12..16 {
            for px in 12..16 {
                x1_buf[ch * h * w + py * w + px] = 1.0;
            }
        }
    }
    let x1 = Tensor::from_vec(x1_buf, [b, c, h, w]).unwrap();
    let sal = build_motion_salience_map(&x1, &c_last).unwrap();
    let sal_vals = sal.to_vec::<f32>().unwrap();
    assert!(sal_vals.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert_eq!(sal_vals[0], 0.0, "static background pixel must have 0.0 motion salience");
    assert!((sal_vals[14 * w + 14] - 1.0).abs() < 1e-5, "4x4 moving ball pixel must saturate to 1.0");

    // Verify exact mean_all(W) == 1.0 BOTH with GT boxes AND self-supervised pseudo-saliency!
    let box_center = FrameBox { class_id: 0, cx: 0.25, cy: 0.25, w: 0.2, h: 0.2 };
    let w_obj = build_object_weight_map(&[vec![box_center], vec![]], h, w, 1.0, 2.0, Device::Cpu).unwrap();
    let w_joint = combine_object_and_motion_weight_map(&w_obj, &sal, 2.0).unwrap();
    assert!(!w_joint.requires_grad());
    let jv = w_joint.to_vec::<f32>().unwrap();
    let mean_j: f64 = jv.iter().map(|&v| v as f64).sum::<f64>() / (jv.len() as f64);
    assert!((mean_j - 1.0).abs() < 1e-5, "joint motion+obj weight mean must be 1.0, got {mean_j}");
    assert!(jv[14 * w + 14] > jv[0] * 2.0, "moving ball must receive boosted flow weight");

    let s3 = Tensor::full([b, 2, 4, 4], 0.25);
    let w_pseudo = build_pseudo_saliency_weight_map(&s3, [h, w], 2.0).unwrap();
    let w_self_sup = combine_object_and_motion_weight_map(&w_pseudo, &sal, 2.5).unwrap();
    let sv = w_self_sup.to_vec::<f32>().unwrap();
    let mean_s: f64 = sv.iter().map(|&v| v as f64).sum::<f64>() / (sv.len() as f64);
    assert!((mean_s - 1.0).abs() < 1e-5, "self-supervised motion weight mean must be 1.0, got {mean_s}");

    // Finite-difference grad_check of motion-weighted flow loss.
    let mut rng = Rng::seed(3201);
    let pred_rand = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let tgt_rand = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let prev_rand = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let sal_16 = build_motion_salience_map(&tgt_rand, &prev_rand).unwrap();
    let w_16 = combine_object_and_motion_weight_map(&Tensor::ones([1, 1, 16, 16]), &sal_16, 2.0).unwrap();
    grad_check_with(
        |xs| {
            let err = xs[0].sub(&tgt_rand)?;
            let l_mse = err.square()?.mul(&w_16)?.mean_all()?;
            let l_l1 = err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mul(&w_16)?.mean_all()?;
            l_mse.add(&l_l1.mul_scalar(0.10)?)
        },
        std::slice::from_ref(&pred_rand),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 44 },
    )
    .unwrap();

    // End-to-end OmniObjectiveConfig::sota() check in both Joint & WorldSelfSupervised modes.
    let sota_cfg = OmniObjectiveConfig::sota();
    sota_cfg.validate().unwrap();
    assert!(sota_cfg.motion_flow_weight > 0.0);
    assert!(sota_cfg.jepa_cosine_weight > 0.0);
    assert!(sota_cfg.jepa_use_ema_target);
    assert!(sota_cfg.context_corrupt_prob > 0.0);

    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(3202)).unwrap();
    let teacher = model.clone_weights().unwrap();
    freeze_model(&teacher);
    let obj = OmniObjective::new(sota_cfg).unwrap();
    let ctx_sota = Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let boxes = vec![vec![box_center], vec![box_center]];
    let (jl, _) = obj
        .compute_joint_step(
            &model,
            Some(&teacher),
            &x1,
            &ctx_sota,
            &act,
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            None,
            &mut Rng::seed(3203),
        )
        .unwrap();
    assert!(jl.is_finite() && jl.flow > 0.0 && jl.perceptual > 0.0 && jl.future_feat > 0.0);
    let (sl, _) = obj
        .compute_world_self_supervised_step(
            &model,
            Some(&teacher),
            &x1,
            &ctx_sota,
            &act,
            None,
            None,
            None,
            &mut Rng::seed(3204),
        )
        .unwrap();
    assert!(sl.is_finite() && sl.flow > 0.0 && sl.future_feat > 0.0);
}

#[test]
fn multi_frame_context_corrupt_determinism_and_zero_x1_leakage() {
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(3301)).unwrap();
    perturb_zero_inits(&model, 3302);

    let mut data_rng = Rng::seed(3303);
    let x1_a = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let x1_b = x1_a.mul_scalar(-2.0).unwrap().add_scalar(0.5).unwrap().clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.3, cy: 0.7, w: 0.2, h: 0.2 }],
        vec![FrameBox { class_id: 3, cx: 0.7, cy: 0.3, w: 0.2, h: 0.2 }],
    ];

    for t_zero_prob in [0.0f32, 1.0f32] {
        let obj_multi = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 1.0,
            context_corrupt_prob: 1.0,
            temporal_det_weight: 0.5,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let obj_single = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 1.0,
            context_corrupt_prob: 0.0,
            temporal_det_weight: 0.5,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();

        let (la, _) = obj_multi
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
                None,
                &mut Rng::seed(9001),
            )
            .unwrap();
        let (lb, _) = obj_multi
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
                None,
                &mut Rng::seed(9001),
            )
            .unwrap();
        let (ls, _) = obj_single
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
                None,
                &mut Rng::seed(9001),
            )
            .unwrap();

        assert!(la.is_finite() && lb.is_finite() && ls.is_finite());
        let pa = la.temporal_prior.expect("pa");
        let pb = lb.temporal_prior.expect("pb");
        let ps = ls.temporal_prior.expect("ps");

        for (lvl, ta, tb, ts) in
            [("f3", &pa.f3, &pb.f3, &ps.f3), ("f4", &pa.f4, &pb.f4, &ps.f4), ("f5", &pa.f5, &pb.f5, &ps.f5)]
        {
            let ba: Vec<u32> = ta.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            let bb: Vec<u32> = tb.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            let bs: Vec<u32> = ts.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(
                ba, bb,
                "t_zero_prob={t_zero_prob}: multi-frame context corruption leaked x1 into temporal_prior.{lvl}"
            );
            assert_ne!(
                ba, bs,
                "t_zero_prob={t_zero_prob}: context_corrupt_prob=1.0 must actually perturb c_last prior.{lvl}"
            );
        }
    }
}

#[test]
fn freeze_encoder_epochs_and_differential_lr_groups() {
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(3401)).unwrap();

    // 1. Differential LR groups for BOTH AdamW and MuSgd.
    for choice in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let tcfg = OmniTrainConfig {
            optimizer: choice,
            lr0: 4e-4,
            head_lr_scale: 3.0,
            encoder_lr_scale: 0.25,
            dynamics_lr_scale: 1.5,
            weight_decay: 1e-2,
            ..OmniTrainConfig::default()
        };
        let opt = tcfg.build_optimizer(&model).unwrap();
        let groups = opt.groups();
        let find =
            |name: &str| groups.iter().find(|g| g.name == name).unwrap_or_else(|| panic!("missing {name}"));
        assert!((find("decay.head").base_lr - 1.2e-3).abs() < 1e-12);
        assert!((find("decay.encoder").base_lr - 1.0e-4).abs() < 1e-12);
        assert!((find("decay.dynamics").base_lr - 6.0e-4).abs() < 1e-12);
        assert!(
            find("decay.encoder")
                .params
                .iter()
                .all(|(n, _)| n.starts_with("encoder.") || n.starts_with("neck."))
        );
        assert!(find("decay.dynamics").params.iter().all(|(n, _)| {
            n.starts_with("dynamics.") || n.starts_with("future_adapter.") || n.starts_with("object_prior.")
        }));
        let bn_base = find("bn");
        assert!(
            bn_base.params.iter().any(|(n, _)| n == "predictive_gate.p3.gamma"),
            "{choice:?}: predictive_gate.p3.gamma must stay in unscaled no-decay bn group"
        );
    }

    // 2. freeze_encoder_epochs = 1: encoder & neck weights stay BITWISE unchanged during epoch 0,
    //    then update cleanly during epoch 1, while detect_head & dynamics update in both epochs.
    let ds_dir = TestDir::new("omni-freeze-enc-ds");
    let run_dir = TestDir::new("omni-freeze-enc-run");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 4, true, 3402);

    let snapshot_bits = |m: &FoloOmniModel| -> Vec<(String, Vec<u32>)> {
        m.named_parameters()
            .into_iter()
            .map(|(n, p)| (n, p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
            .collect()
    };
    let init_snap = snapshot_bits(&model);

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        encoder_lr_scale: 0.5,
        dynamics_lr_scale: 1.5,
        freeze_encoder_epochs: 1,
        weight_decay: 1e-2,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        seed: 3403,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_world(
        model,
        train_ds.clone(),
        None,
        tcfg.clone(),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();

    // Epoch 0 (frozen encoder + neck).
    let r0 = trainer.train_epoch(0, None).unwrap().expect("epoch 0");
    assert!(r0.train_loss.is_finite());
    let after_e0 = snapshot_bits(trainer.model());
    let mut enc_checked = 0usize;
    let mut non_enc_changed = 0usize;
    for ((n, b_init), (_, b_e0)) in init_snap.iter().zip(after_e0.iter()) {
        if n.starts_with("encoder.") || n.starts_with("neck.") {
            assert_eq!(b_init, b_e0, "frozen parameter `{n}` must be bitwise unchanged during epoch 0");
            enc_checked += 1;
        } else if b_init != b_e0 {
            non_enc_changed += 1;
        }
    }
    assert!(enc_checked > 10 && non_enc_changed > 5);

    // Resume from epoch-1 checkpoint and run epoch 1 (unfrozen!).
    let ckpt = run_dir.path().join("weights").join("last.folo");
    drop(trainer);
    let mut resumed = OmniTrainer::resume(&ckpt, train_ds, None, Some(run_dir.path().to_path_buf())).unwrap();
    let r1 = resumed.train_epoch(1, None).unwrap().expect("epoch 1");
    assert!(r1.train_loss.is_finite());
    let after_e1 = snapshot_bits(resumed.model());
    let enc_changed = after_e0
        .iter()
        .zip(after_e1.iter())
        .filter(|((n, b0), (_, b1))| (n.starts_with("encoder.") || n.starts_with("neck.")) && b0 != b1)
        .count();
    assert!(enc_changed > 10, "encoder + neck weights must update once unfrozen in epoch 1");
}

#[test]
fn aux_vision_co_training_converges_both_world_and_vision() {
    let world_dir = TestDir::new("omni-cotrain-world-ds");
    let vis_dir = TestDir::new("omni-cotrain-vis-ds");
    let train_world = make_arena_world_ds(&world_dir, 2, 4, false, 3501);

    let synth_cfg = SyntheticConfig { images: 4, imgsz: 32, seed: 3502, ..Default::default() };
    write_yolo(&synth_cfg, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded_vis = open(vis_dir.path()).unwrap();
    let vis_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded_vis.split(Split::Train).clone());

    // 1. Class-name mismatch must be rejected cleanly.
    let wrong_mcfg = tiny_arena_model_cfg(2, 0);
    let wrong_model = FoloOmniModel::new(wrong_mcfg, &mut Rng::seed(3503)).unwrap();
    let tcfg_err = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 1,
        batch_size: 2,
        aux_vision_every: 1,
        val_every: 0,
        ..OmniTrainConfig::default()
    };
    let trainer_err = OmniTrainer::new_world(wrong_model, train_world.clone(), None, tcfg_err, None).unwrap();
    assert!(
        trainer_err.with_aux_vision_dataset(vis_ds.clone(), None).is_err(),
        "mismatched class names between model and aux vision dataset must be rejected"
    );

    // 2. Co-train WorldSelfSupervised + static YOLO vision dataset: BOTH flow and det losses decrease!
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded_vis.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(loaded_vis.classes.clone())
    .with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(3504)).unwrap();

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 6,
        batch_size: 2,
        lr0: 2e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        aux_vision_every: 1,
        aux_vision_weight: 0.5,
        val_every: 0,
        seed: 3505,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            motion_flow_weight: 1.5,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let aug =
        AugmentConfig { mosaic: 0.0, mixup: 0.0, copy_paste: 0.0, fliplr: 0.5, ..AugmentConfig::default() };
    let mut trainer = OmniTrainer::new_world(model, train_world, None, tcfg, None)
        .unwrap()
        .with_aux_vision_dataset(vis_ds, Some(aug))
        .unwrap();
    let sum = trainer.run(None, None).unwrap();
    let first = sum.epoch_reports.first().unwrap().train_loss;
    let last = sum.epoch_reports.last().unwrap().train_loss;
    assert!(first.is_finite() && last.is_finite());
    assert!(first.det > 0.0 && last.det > 0.0, "aux vision det loss must be tracked in WorldSelfSupervised");
    assert!(
        last.flow < first.flow,
        "world flow loss must decrease under co-training: first={} last={}",
        first.flow,
        last.flow
    );
    assert!(
        last.det < first.det,
        "aux vision det loss must decrease under co-training: first={} last={}",
        first.det,
        last.det
    );
}

#[test]
fn val_map50_reporting_and_joint_composite_best_selection() {
    // 1. Validate OmniBestMetric validation & serde round-trip.
    assert!(OmniBestMetric::ValPsnr.validate().is_ok());
    assert!(OmniBestMetric::ValDetLoss.validate().is_ok());
    assert!(OmniBestMetric::joint_balanced().validate().is_ok());
    assert!(OmniBestMetric::JointComposite { psnr_weight: 0.0, map50_weight: 0.0 }.validate().is_err());
    assert!(OmniBestMetric::JointComposite { psnr_weight: -1.0, map50_weight: 1.0 }.validate().is_err());
    let bm = OmniBestMetric::JointComposite { psnr_weight: 1.0, map50_weight: 25.0 };
    let bm_back: OmniBestMetric = serde_json::from_str(&serde_json::to_string(&bm).unwrap()).unwrap();
    assert_eq!(bm_back, bm);

    // 2. Joint mode with val_ds + JointComposite reports val_map50 and persists best_val_map50 on resume.
    let train_dir = TestDir::new("omni-map50-train");
    let val_dir = TestDir::new("omni-map50-val");
    let run_dir = TestDir::new("omni-map50-run");
    let train_ds = make_arena_world_ds(&train_dir, 2, 4, true, 3601);
    let val_ds = make_arena_world_ds(&val_dir, 1, 4, true, 3602);

    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(3603)).unwrap();
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        best_metric: OmniBestMetric::joint_balanced(),
        val_every: 1,
        val_episodes: 1,
        val_horizon: 2,
        seed: 3604,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        tcfg.clone(),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.val_psnr_1step.is_some_and(f32::is_finite));
    assert!(rep1.val_det_loss.is_some_and(f32::is_finite));
    let m50 = rep1.val_map50.expect("Joint boxed validation must report val_map50");
    assert!(m50.is_finite() && (0.0..=1.0).contains(&m50), "val_map50 out of range: {m50}");
    assert!(rep1.is_best);

    // Resume into epoch 2 and check summary.best_val_map50.
    let ckpt = run_dir.path().join("weights").join("last.folo");
    drop(trainer);
    let mut resumed =
        OmniTrainer::resume(&ckpt, train_ds, Some(val_ds), Some(run_dir.path().to_path_buf())).unwrap();
    let sum = resumed.run(None, None).unwrap();
    assert_eq!(sum.epoch_reports.len(), 1);
    assert!(sum.epoch_reports[0].val_map50.is_some());
    assert!(sum.best_val_map50.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)));

    // 3. VisionOnly validation also computes val_map50 in the exact same forward pass.
    let vis_dir = TestDir::new("omni-map50-vis");
    let synth_cfg = SyntheticConfig { images: 4, imgsz: 32, seed: 3605, ..Default::default() };
    write_yolo(&synth_cfg, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(vis_dir.path()).unwrap();
    let vis_train: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let vis_val: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let vis_mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let vis_model = FoloOmniModel::new(vis_mcfg, &mut Rng::seed(3606)).unwrap();
    let vis_tcfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 1,
        batch_size: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        best_metric: OmniBestMetric::ValDetLoss,
        val_every: 1,
        seed: 3607,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut vis_trainer =
        OmniTrainer::new_vision(vis_model, vis_train, Some(vis_val), vis_tcfg, None).unwrap();
    let vis_sum = vis_trainer.run(None, None).unwrap();
    let vrep = &vis_sum.epoch_reports[0];
    assert!(vrep.val_det_loss.is_some_and(f32::is_finite));
    assert!(vrep.val_map50.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert_eq!(vis_sum.best_val_map50, vrep.val_map50);
}

/// Manual GPU acceptance benchmark comparing `OmniObjectiveConfig::default()` vs
/// `OmniObjectiveConfig::sota()` + `OmniBestMetric::joint_balanced()` on `breakout` `64×64`.
///
/// Run with:
/// `cargo test -p folo-omni --test train -- --ignored --nocapture gpu_breakout_baseline_vs_sota`
#[test]
#[ignore = "manual GPU acceptance benchmark comparing baseline vs OmniObjectiveConfig::sota()"]
fn gpu_breakout_baseline_vs_sota_convergence_check() {
    use folo_data::Image;
    use folo_data::world::{Action, WorldDataset, WorldSynthConfig, open_world, write_world_synth};
    use folo_omni::{OmniRolloutEngine, TemporalDetectEngine};
    use folo_vision::boxes::Xyxy;
    use folo_vision::metrics::{Evaluator, Truth};
    use folo_vision::nms::NmsConfig;
    use folo_world::{RolloutEngine, SampleConfig, WorldEvalConfig, WorldEvaluator};

    let Ok(dev) = folo_gpu::init() else {
        eprintln!("skipping GPU convergence check: no GPU adapter available");
        return;
    };

    let train_dir = TestDir::new("omni-gpu-sota-train");
    let val_dir = TestDir::new("omni-gpu-sota-val");
    let mk = |dir: &TestDir, eps: usize, seed: u64| -> Arc<dyn WorldDataset> {
        let cfg = WorldSynthConfig {
            environment: "breakout".into(),
            episodes: eps,
            val_fraction: 0.0,
            resolution: [64, 64],
            max_steps: 24,
            seed,
            include_boxes: true,
            ..WorldSynthConfig::default()
        };
        write_world_synth(&cfg, dir.path()).unwrap();
        Arc::new(open_world(dir.path()).unwrap().train)
    };
    let train_ds = mk(&train_dir, 24, 9101);
    let val_ds = mk(&val_dir, 6, 9102);
    let val_boxes = val_ds.load_boxes().unwrap().expect("val boxes");
    let classes: Vec<String> =
        folo_data::world::env_entity_classes("breakout").unwrap().iter().map(|s| (*s).to_string()).collect();

    let run_variant = |label: &str, obj_cfg: OmniObjectiveConfig, best_metric: OmniBestMetric| {
        let mcfg = OmniModelConfig::new(
            OmniScale::Nano,
            [64, 64],
            classes.len(),
            4,
            WorldActionConfig::from_action_space(train_ds.action_space()).unwrap(),
        )
        .with_class_names(classes.clone())
        .with_reward_done(true);
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(9103)).unwrap();
        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 10,
            batch_size: 16,
            lr0: 5e-4,
            head_lr_scale: 2.5,
            warmup_epochs: 1.0,
            use_ema: true,
            amp: true,
            self_forcing_prob: 0.2,
            best_metric,
            val_every: 2,
            val_episodes: 4,
            val_horizon: 8,
            sample: SampleConfig { num_steps: 2, ..SampleConfig::default() },
            cache_ram: true,
            seed: 9104,
            device: dev,
            objective: obj_cfg,
            ..OmniTrainConfig::default()
        };
        let t0 = std::time::Instant::now();
        let mut trainer =
            OmniTrainer::new_world(model, train_ds.clone(), Some(val_ds.clone()), tcfg, None).unwrap();
        let sum = trainer.run(None, None).unwrap();
        let train_s = t0.elapsed().as_secs_f64();
        let best = trainer.into_best_model().unwrap();

        // 1. World rollout PSNR / SSIM @ H=8.
        let mut w_eng = RolloutEngine::new(
            best.clone_weights().unwrap(),
            SampleConfig { num_steps: 2, ..SampleConfig::default() },
            7,
        )
        .unwrap();
        let w_eval = WorldEvaluator::evaluate_dataset(
            &mut w_eng,
            val_ds.as_ref(),
            &WorldEvalConfig {
                sample: SampleConfig { num_steps: 2, ..SampleConfig::default() },
                horizon: 8,
                max_episodes: 6,
                counterfactual_pairs: 2,
                counterfactual_horizon: 4,
                seed: 7,
                ..WorldEvalConfig::default()
            },
        )
        .unwrap();

        // 2. Clean mAP@50, Anticipatory h=1/h=4 mAP@50, and 2-frame sustained blackout recovery.
        let nms = NmsConfig::val();
        let mut ev_clean = Evaluator::new(classes.len());
        let mut ev_fp1 = Evaluator::new(classes.len());
        let mut ev_fp4 = Evaluator::new(classes.len());
        let mut ev_blk2_on = Evaluator::new(classes.len());
        let mut ev_blk2_off = Evaluator::new(classes.len());
        let to_truths = |fbs: &[FrameBox]| -> Vec<Truth> {
            fbs.iter()
                .map(|b| Truth {
                    bbox: Xyxy::new(
                        (b.cx - b.w * 0.5) * 64.0,
                        (b.cy - b.h * 0.5) * 64.0,
                        (b.cx + b.w * 0.5) * 64.0,
                        (b.cy + b.h * 0.5) * 64.0,
                    ),
                    class: b.class_id,
                })
                .collect()
        };
        let black = Image::new(64, 64, [0, 0, 0]);

        let mut td_on = TemporalDetectEngine::new(best.clone_weights().unwrap(), nms.clone(), 0.5)
            .unwrap()
            .with_predictive_fusion(true);
        let mut td_off = TemporalDetectEngine::new(best.clone_weights().unwrap(), nms.clone(), 0.5)
            .unwrap()
            .with_predictive_fusion(false);
        let mut r_eng = OmniRolloutEngine::new(
            best.clone_weights().unwrap(),
            SampleConfig { num_steps: 2, ..SampleConfig::default() },
            11,
        )
        .unwrap();

        for ep in 0..val_ds.len() {
            let ep_id = val_ds.episode_id(ep);
            let ep_boxes = &val_boxes.episodes[ep_id];
            let tr = val_ds.get_transitions(ep).unwrap();
            let frames: Vec<Image> =
                (0..val_ds.episode_len(ep)).map(|i| val_ds.get_frame(ep, i).unwrap()).collect();

            // Clean single-frame detection across frames 4..16.
            for fi in 4..16.min(frames.len()) {
                let dets = best.detect_image(&frames[fi], &nms, 0.5).unwrap();
                ev_clean.add_image(&dets, &to_truths(&ep_boxes[fi]));
            }

            // Anticipatory FuturePyramid h=1 and h=4 from context [0..4].
            if frames.len() >= 9 {
                r_eng.reset_frames(&frames[0..4], Some(11 + ep as u64)).unwrap();
                for h_step in 1..=4 {
                    let act = Action::Discrete(tr.actions_discrete[3 + h_step - 1]);
                    let step = r_eng.step(&act).unwrap();
                    if h_step == 1 || h_step == 4 {
                        let dets = step.anticipated_detections(r_eng.model(), &nms, 0.5).unwrap();
                        let gt = to_truths(&ep_boxes[3 + h_step]);
                        if h_step == 1 {
                            ev_fp1.add_image(&dets, &gt);
                        } else {
                            ev_fp4.add_image(&dets, &gt);
                        }
                    }
                }
            }

            // 2-frame sustained blackout: warm stream on clean frames [0..6], then feed TWO consecutive
            // all-black frames at t=6 and t=7 and grade frame t=7!
            if frames.len() >= 10 {
                let _ = td_on.reset(&frames[0], 11 + ep as u64).unwrap();
                let _ = td_off.reset(&frames[0], 11 + ep as u64).unwrap();
                for fi in 1..6 {
                    let prev_a = Action::Discrete(tr.actions_discrete[fi - 1]);
                    let _ = td_on.detect_next(&frames[fi], Some(&prev_a)).unwrap();
                    let _ = td_off.detect_next(&frames[fi], Some(&prev_a)).unwrap();
                }
                let a5 = Action::Discrete(tr.actions_discrete[5]);
                let _ = td_on.detect_next(&black, Some(&a5)).unwrap();
                let _ = td_off.detect_next(&black, Some(&a5)).unwrap();
                let a6 = Action::Discrete(tr.actions_discrete[6]);
                let out_on = td_on.detect_next(&black, Some(&a6)).unwrap();
                let out_off = td_off.detect_next(&black, Some(&a6)).unwrap();
                let gt7 = to_truths(&ep_boxes[7]);
                ev_blk2_on.add_image(&out_on.detections, &gt7);
                ev_blk2_off.add_image(&out_off.detections, &gt7);
            }
        }

        let clean_m50 = ev_clean.compute().map50;
        let fp1_m50 = ev_fp1.compute().map50;
        let fp4_m50 = ev_fp4.compute().map50;
        let blk2_on_m50 = ev_blk2_on.compute().map50;
        let blk2_off_m50 = ev_blk2_off.compute().map50;
        let psnrs: Vec<f32> = w_eval.report.rollout.iter().filter_map(|m| m.psnr).collect();
        let mean_psnr8 =
            if psnrs.is_empty() { 0.0 } else { psnrs.iter().sum::<f32>() / (psnrs.len() as f32) };
        eprintln!(
            "[{label}] train={train_s:.1}s best_ep={:?} val_psnr1={:.2}dB mean_psnr8={:.2}dB ssim1={:.4} clean_mAP50={:.4} fp_h1={:.4} fp_h4={:.4} blk2_off={:.4} blk2_on={:.4}",
            sum.best_epoch,
            w_eval.report.psnr_1step.unwrap_or(0.0),
            mean_psnr8,
            w_eval.report.ssim_1step,
            clean_m50,
            fp1_m50,
            fp4_m50,
            blk2_off_m50,
            blk2_on_m50,
        );
    };

    run_variant("baseline", OmniObjectiveConfig::default(), OmniBestMetric::ValPsnr);
    run_variant("sota", OmniObjectiveConfig::sota(), OmniBestMetric::joint_balanced());
}
