//! End-to-end trainer convergence, occlusion recovery, bit-exact CPU resume (`AdamW`, `MuSgd`,
//! `sota_v2`, adaptive balance, perceptual, VisionOnly), and GPU F16 AMP smoke tests.

use folo_vision::loss::{ImageTargets, LossConfig, detection_loss};
use folo_world::WorldOptimizerChoice;

use crate::prelude::*;
use crate::{common, set_fields, *};

#[test]
fn joint_and_sota_v2_convergence_checkpoint_and_gate_clamp() {
    let (ds_dir, run_dir) = (TestDir::new("omni-joint-conv-ds"), TestDir::new("omni-joint-conv-run"));
    let train_ds = make_arena_world_ds(&ds_dir, 2, 3, true, 77);
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true).with_reward_done(false);
    let model = new_model(mcfg, 8803);
    let g = model.predictive_gate.as_ref().unwrap();
    common::copy_no_grad(&g.p3.gamma, &Tensor::full(g.p3.gamma.dims(), -0.35));
    common::copy_no_grad(&g.p4.gamma, &Tensor::full(g.p4.gamma.dims(), 1.45));
    let sota_cfg = set_fields!(joint_cfg(12, 3, 8804);
        lr0 = 2e-3, warmup_epochs = 1.0, lr_min_ratio = 0.1, grad_clip = 5.0, use_ema = true,
        adaptive_task_balance = true, val_every = 6, val_episodes = 2, val_horizon = 2,
        sample = SampleConfig::new(OdeSolver::Euler, 1),
        objective = set_fields!(OmniObjectiveConfig::sota_v2(); loss_cfg = LossConfig::default()),
    );
    let mut trainer = OmniTrainer::new_world(
        model,
        train_ds.clone(),
        Some(train_ds),
        sota_cfg,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let ssum = trainer.run(None, None).unwrap();
    let (mid, last) = (&ssum.epoch_reports[5], ssum.epoch_reports.last().unwrap());
    let mean3 = |sl: &[folo_omni::OmniEpochReport], f: fn(&folo_omni::OmniEpochReport) -> f32| {
        sl.iter().map(f).sum::<f32>() / 3.0
    };
    assert!(
        mean3(&ssum.epoch_reports[9..], |r| r.train_loss.flow)
            < mean3(&ssum.epoch_reports[..3], |r| r.train_loss.flow) * 0.85
            && mean3(&ssum.epoch_reports[9..], |r| r.train_loss.det)
                < mean3(&ssum.epoch_reports[..3], |r| r.train_loss.det) * 0.70
            && last.val_psnr_1step.unwrap() > 18.0
            && last.val_det_loss.unwrap() < mid.val_det_loss.unwrap()
            && last.val_map50.unwrap() > 0.30
    );
    let gate = trainer.model().predictive_gate.as_ref().unwrap();
    for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
        assert!(f32_vec(g).iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    }
    let (loaded, meta) = load_omni_weights(run_dir.path().join("weights/best.folo")).unwrap();
    assert!(meta.model.num_classes == 4 && !loaded.is_training());
}

#[test]
fn temporal_prior_beats_stateless_detection_under_blackout() {
    let occ_dir = TestDir::new("omni-occ-rec-ds");
    let occ_ds = make_arena_world_ds(&occ_dir, 2, 5, true, 123);
    let occ_cfg = set_fields!(joint_cfg(14, 4, 19);
        lr0 = 4e-3, warmup_epochs = 1.0, lr_min_ratio = 0.3, grad_clip = 5.0,
        objective.t_zero_prob = 1.0, objective.context_noise_prob = 0.0, objective.cfg_drop_prob = 0.0,
        objective.det_loss_weight = 0.5, objective.iou_loss_weight = 0.0, objective.obj_flow_weight = 2.0,
        objective.future_feat_weight = 0.5, objective.future_det_weight = 0.8,
        objective.temporal_corrupt_prob = 0.9, objective.temporal_det_weight = 1.5,
    );
    let mut occ_tr = new_world_tr(
        tiny_arena_model_cfg(2, 0).with_predictive_fusion(true).with_reward_done(false),
        5,
        occ_ds.clone(),
        None,
        occ_cfg,
        None,
    )
    .unwrap();
    occ_tr.run(None, None).unwrap();
    let trained = occ_tr.into_model();
    trained.eval();
    let g = trained.predictive_gate.as_ref().unwrap();
    assert!([&g.p3.gamma, &g.p4.gamma, &g.p5.gamma].into_iter().flat_map(f32_vec).any(|v| v.abs() > 1e-4));

    let batch = first_world_batch(occ_ds, 8, true, false, false, 0);
    let [b, t, c, h, w] = batch.shape;
    let plane = c * h * w;
    let ctx_buf: Vec<f32> = (0..b)
        .flat_map(|bi| batch.frames[bi * t * plane..bi * t * plane + 2 * plane].iter().copied())
        .collect();
    let act_buf: Vec<u32> = (0..b)
        .flat_map(|bi| [batch.actions_discrete[bi * (t - 1)], batch.actions_discrete[bi * (t - 1) + 1]])
        .collect();
    let targets: Vec<ImageTargets> = (0..b)
        .map(|bi| {
            let mut it = ImageTargets::default();
            for fb in &batch.frame_boxes.as_ref().unwrap()[bi][2] {
                let bx = folo_vision::Cxcywh::new(fb.cx * 32.0, fb.cy * 32.0, fb.w * 32.0, fb.h * 32.0)
                    .to_xyxy()
                    .clip(32.0, 32.0);
                if bx.x2 > bx.x1 && bx.y2 > bx.y1 {
                    it.boxes.push(bx);
                    it.labels.push(fb.class_id);
                }
            }
            it
        })
        .collect();
    let _ng = no_grad();
    let (z, z1) = (Tensor::zeros([b, c, h, w]), Tensor::zeros([b]));
    let prior = vel_step(
        &trained,
        &z,
        &t_f32(&ctx_buf, [b, 2 * c, h, w]),
        &z1,
        &z1,
        &t_u32(&act_buf, [b, 2]),
        None,
        None,
        true,
    )
    .future_pyramid
    .unwrap();
    let det_l = |h: &folo_vision::model::v2::HeadOutputV2| {
        detection_loss(&h.box_raw, &h.cls_raw, &h.anchors, &targets, &LossConfig::default())
            .unwrap()
            .total_value
    };
    assert!(
        det_l(&trained.forward_vision_with_prior(&z, &prior).unwrap().0)
            < det_l(&trained.forward_vision(&z).unwrap().0)
    );
}

#[test]
fn vision_only_and_self_supervised_convergence_and_guards() {
    let vdir = TestDir::new("omni-visonly-ds");
    let (vtrain, vval, vmcfg) = make_tiny_vision_ds(&vdir, 10, 32, 31);
    let vcfg = set_fields!(vision_cfg(6, 4, 21); lr0 = 4e-3, warmup_epochs = 1.0, lr_min_ratio = 0.2, grad_clip = 5.0, use_ema = true, val_every = 3, objective.loss_cfg = LossConfig::default());
    let vsum = new_vision_tr(vmcfg.clone(), 2, vtrain.clone(), Some(vval.clone()), vcfg, None)
        .unwrap()
        .run(None, None)
        .unwrap();
    assert!(
        vsum.best_val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0)
            && vsum.epoch_reports.last().unwrap().train_loss.det
                < vsum.epoch_reports[0].train_loss.det * 0.85
            && vsum.final_train_loss.flow == 0.0
    );
    let mut vsw = vmcfg.class_names.clone();
    vsw.swap(0, 1);
    assert!(
        new_vision_tr(
            vmcfg.clone().with_class_names(vsw),
            3,
            vtrain.clone(),
            None,
            vision_cfg(1, 2, 1),
            None
        )
        .is_err()
    );

    // VisionOnly resume preserves best_val_det_loss.
    let vrun = TestDir::new("omni-vis-res-run");
    let base_cfg =
        set_fields!(vision_cfg(2, 4, 83); lr0 = 2e-3, warmup_epochs = 0.5, val_every = 1, use_ema = true);
    let mut vt1 =
        new_vision_tr(vmcfg, 82, vtrain.clone(), Some(vval.clone()), base_cfg.clone(), Some(&vrun)).unwrap();
    let ep1_vdet = run_until_epoch(&mut vt1, 1).best_val_det_loss.unwrap();
    drop(vt1);
    let s2 = resume_vis_cfg(
        vrun.join("weights/last.folo"),
        set_fields!(base_cfg; epochs = 3, val_every = 0),
        vtrain,
        Some(vval),
        Some(&vrun),
    )
    .run(None, None)
    .unwrap();
    assert_eq!(s2.best_val_det_loss.map(f32::to_bits), Some(ep1_vdet.to_bits()));

    // WorldSelfSupervised convergence + Joint rejects unboxed dataset.
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let ss_dir = TestDir::new("omni-selfsup-ds");
    let ss_ds = make_arena_world_ds(&ss_dir, 1, 6, false, 88);
    assert!(new_world_tr(mcfg.clone(), 1, ss_ds.clone(), None, joint_cfg(1, 2, 1), None).is_err());
    let ss_cfg = set_fields!(joint_cfg(8, 2, 9); mode = OmniTrainMode::WorldSelfSupervised, lr0 = 3e-3, warmup_epochs = 1.0, objective.t_zero_prob = 1.0, objective.context_noise_prob = 0.0, objective.cfg_drop_prob = 0.0, objective.obj_flow_weight = 3.0, objective.future_feat_weight = 0.15);
    let sssum = new_world_tr(mcfg, 3, ss_ds, None, ss_cfg, None).unwrap().run(None, None).unwrap();
    assert!(
        sssum.epoch_reports.last().unwrap().train_loss.flow < sssum.epoch_reports[0].train_loss.flow
            && sssum.final_train_loss.det == 0.0
            && sssum.final_train_loss.future_feat > 0.0
    );
}

#[test]
fn bit_exact_world_resume_adamw_musgd_bptt_and_sota_v2() {
    let ds_dir = TestDir::new("omni-resume-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 55);
    let mcfg = tiny_arena_model_cfg(2, 8);
    let bptt = |plw: f32| {
        set_fields!(joint_cfg(2, 2, 77);
            bptt_steps = 2, self_forcing_prob = 0.8, self_forcing_steps = 1, self_forcing_ramp_epochs = 1,
            context_noise_std = 0.05, objective.t_zero_prob = 0.5, objective.context_noise_prob = 0.25,
            objective.cfg_drop_prob = 0.1, objective.temporal_corrupt_prob = 0.4, objective.perceptual_loss_weight = plw,
        )
    };
    for (tag, opt, raw_cfg) in [
        ("adamw-bptt", WorldOptimizerChoice::AdamW, bptt(0.2)),
        ("musgd-bptt", WorldOptimizerChoice::MuSgd, bptt(0.0)),
        (
            "sota-v2-adapt",
            WorldOptimizerChoice::AdamW,
            set_fields!(joint_cfg(2, 4, 77); adaptive_task_balance = true, objective = OmniObjectiveConfig::sota_v2()),
        ),
    ] {
        let cfg = set_fields!(raw_cfg; optimizer = opt, weight_decay = 1e-2, warmup_epochs = 0.25, lr_min_ratio = 0.1, grad_clip = 2.0, use_ema = true);
        let run_b = TestDir::new(&format!("omni-res-{tag}"));
        let mut ta = new_world_tr(mcfg.clone(), 999, train_ds.clone(), None, cfg.clone(), None).unwrap();
        let sum_a = ta.run(None, None).unwrap();

        let mut tb1 =
            new_world_tr(mcfg.clone(), 999, train_ds.clone(), None, cfg.clone(), Some(&run_b)).unwrap();
        let sum_b1 = run_until_epoch(&mut tb1, 1);
        assert!(sum_b1.stopped && sum_b1.epochs_completed == 1);
        if cfg.self_forcing_prob > 0.0 {
            assert!(tb1.self_forcing_replacements() > 0);
        }
        drop(tb1);

        let ckpt = run_b.join("weights/last.folo");
        if cfg.adaptive_task_balance {
            assert!(
                OmniTrainer::resume_with_config(
                    &ckpt,
                    set_fields!(cfg.clone(); adaptive_task_balance = false),
                    train_ds.clone(),
                    None,
                    None
                )
                .is_err()
            );
        }
        let mut tb2 = resume_world(&ckpt, train_ds.clone(), None, Some(&run_b));
        let sum_b2 = tb2.run(None, None).unwrap();
        assert_eq!(
            (sum_b2.steps_completed, sum_b2.final_train_loss.total.to_bits()),
            (sum_a.steps_completed, sum_a.final_train_loss.total.to_bits())
        );
        assert_models_bit_identical(ta.model(), tb2.model(), &format!("{tag} live"));
        assert_models_bit_identical(ta.ema_model().unwrap(), tb2.ema_model().unwrap(), &format!("{tag} ema"));
    }
}

#[test]
fn gpu_f16_amp_sota_v2_perceptual_bptt_and_gate_smoke() {
    let Some(gpu_dev) = common::gpu() else { return };
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    let (ds_dir, val_dir) = (TestDir::new("omni-gpu-amp-ds"), TestDir::new("omni-gpu-amp-val"));
    let (train_ds, val_ds) =
        (make_arena_world_ds(&ds_dir, 2, 4, true, 8701), make_arena_world_ds(&val_dir, 1, 4, true, 8702));
    let model = new_model(tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true), 8703);
    let cfg = set_fields!(joint_cfg(2, 2, 8704);
        grad_accum_steps = 2, weight_decay = 1e-2, grad_clip = 5.0, use_ema = true,
        amp = ctx.caps().shader_f16, bptt_steps = 2, self_forcing_prob = 0.5, self_forcing_ramp_epochs = 0,
        context_noise_std = 0.05, adaptive_task_balance = true, val_every = 1, val_episodes = 1,
        val_horizon = 2, sample = SampleConfig::new(OdeSolver::Euler, 1), device = gpu_dev,
        objective = OmniObjectiveConfig::sota_v2(),
    );
    let mut trainer = OmniTrainer::new_world(model, train_ds, Some(val_ds), cfg, None).unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert!(
        sum.epochs_completed == 2
            && sum.final_train_loss.is_finite()
            && sum.final_train_loss.perceptual > 0.0
            && sum.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite)
    );
    assert!(
        common::to_cpu_f32(&trainer.model().predictive_gate.as_ref().unwrap().p3.gamma)
            .iter()
            .any(|v| v.abs() > 0.0)
    );
}
