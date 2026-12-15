//! End-to-end trainer convergence, occlusion recovery, bit-exact CPU resume (`AdamW`, `MuSgd`,
//! `sota_v2`, adaptive balance, perceptual, VisionOnly), and GPU F16 AMP smoke tests.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{
    FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig, WorldDataset, WorldSynthConfig,
    open_world, write_world_synth,
};
use folo_nn::{EmaPowerConfig, ModelEma, Module};
use folo_omni::{
    FoloOmniModel, OmniBestMetric, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale,
    OmniTrainConfig, OmniTrainer, load_omni_weights,
};
use folo_test_support::TestDir;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, LossConfig, detection_loss};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldOptimizerChoice};

use crate::{
    assert_models_bit_identical, common, joint_cfg, make_arena_world_ds, make_tiny_vision_ds, new_model,
    new_vision_tr, new_world_tr, resume_vis_cfg, run_until_epoch, tiny_arena_model_cfg, vision_cfg,
};

#[test]
fn joint_convergence_checkpoint_and_gate_clamp() {
    const EPOCHS: u32 = 10;
    let ds_dir = TestDir::new("omni-joint-conv-ds");
    let run_dir = TestDir::new("omni-joint-conv-run");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 3, true, 77);
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(1)).unwrap();
    {
        let _ng = no_grad();
        let g = model.predictive_gate.as_ref().unwrap();
        g.p3.gamma.copy_from(&Tensor::full(g.p3.gamma.dims(), -0.35)).unwrap();
        g.p4.gamma.copy_from(&Tensor::full(g.p4.gamma.dims(), 1.45)).unwrap();
    }
    let cfg = OmniTrainConfig {
        lr0: 2.5e-3,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.25,
        grad_clip: 5.0,
        use_ema: true,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.20,
            logit_mean: -0.55,
            logit_std: 0.7,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.15,
            iou_loss_weight: 0.25,
            obj_flow_weight: 3.0,
            future_feat_weight: 0.15,
            future_det_weight: 0.15,
            temporal_corrupt_prob: 0.30,
            temporal_det_weight: 0.15,
            loss_cfg: LossConfig::default(),
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(EPOCHS, 2, 7)
    };
    let mut trainer =
        OmniTrainer::new_world(model, train_ds, None, cfg, Some(run_dir.path().to_path_buf())).unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert!(!sum.stopped && sum.epochs_completed == EPOCHS && sum.steps_completed > 0);
    assert_eq!(sum.epoch_reports.len(), EPOCHS as usize);
    let (first, last) = (sum.epoch_reports[0].train_loss, sum.epoch_reports.last().unwrap().train_loss);
    assert!(first.is_finite() && last.is_finite());
    assert!(
        last.flow < first.flow * 0.80
            && last.det < first.det * 0.80
            && last.future_det < first.future_det * 0.80
            && last.temporal_det < first.temporal_det * 0.80,
        "joint losses: first={first:?}, last={last:?}"
    );
    let gate = trainer.model().predictive_gate.as_ref().unwrap();
    for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
        assert!(g.to_vec::<f32>().unwrap().iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    }
    let (loaded, meta) = load_omni_weights(run_dir.path().join("weights/best.folo")).unwrap();
    assert_eq!(meta.model.num_classes, 4);
    assert!(!loaded.is_training());
}

#[test]
fn sota_v2_adaptive_balance_convergence_and_validation() {
    const EPOCHS: u32 = 12;
    let ds_dir = TestDir::new("omni-sota-conv-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 3, true, 77);
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let mut sota_obj = OmniObjectiveConfig::sota_v2();
    sota_obj.loss_cfg = LossConfig::default();
    let sota_cfg = OmniTrainConfig {
        lr0: 2e-3,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.1,
        grad_clip: 5.0,
        use_ema: true,
        adaptive_task_balance: true,
        val_every: EPOCHS / 2,
        val_episodes: 2,
        val_horizon: 2,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        objective: sota_obj,
        ..joint_cfg(EPOCHS, 3, 8804)
    };
    let mut sota_tr =
        new_world_tr(mcfg.with_reward_done(false), 8803, train_ds.clone(), Some(train_ds), sota_cfg, None)
            .unwrap();
    let ssum = sota_tr.run(None, None).unwrap();
    let reports = &ssum.epoch_reports;
    assert_eq!(reports.len(), EPOCHS as usize);
    let mid = &reports[reports.len() / 2 - 1];
    let last = reports.last().unwrap();
    let f3_flow = reports[..3].iter().map(|r| r.train_loss.flow).sum::<f32>() / 3.0;
    let l3_flow = reports[reports.len() - 3..].iter().map(|r| r.train_loss.flow).sum::<f32>() / 3.0;
    let f3_det = reports[..3].iter().map(|r| r.train_loss.det).sum::<f32>() / 3.0;
    let l3_det = reports[reports.len() - 3..].iter().map(|r| r.train_loss.det).sum::<f32>() / 3.0;
    assert!(
        l3_flow < f3_flow * 0.85 && l3_det < f3_det * 0.70,
        "first/last three epochs: flow {f3_flow} -> {l3_flow}, det {f3_det} -> {l3_det}"
    );
    assert!(last.val_psnr_1step.unwrap() > 18.0);
    assert!(last.val_det_loss.unwrap() < mid.val_det_loss.unwrap());
    assert!(last.val_map50.unwrap() > 0.30);
}

#[test]
fn temporal_prior_beats_stateless_detection_under_blackout() {
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let occ_dir = TestDir::new("omni-occ-rec-ds");
    let occ_ds = make_arena_world_ds(&occ_dir, 2, 5, true, 123);
    let occ_cfg = OmniTrainConfig {
        lr0: 4e-3,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.3,
        grad_clip: 5.0,
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.5,
            iou_loss_weight: 0.0,
            obj_flow_weight: 2.0,
            future_feat_weight: 0.5,
            future_det_weight: 0.8,
            temporal_corrupt_prob: 0.9,
            temporal_det_weight: 1.5,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(14, 4, 19)
    };
    let mut occ_tr =
        new_world_tr(mcfg.with_reward_done(false), 5, occ_ds.clone(), None, occ_cfg, None).unwrap();
    occ_tr.run(None, None).unwrap();
    let trained = occ_tr.into_model();
    trained.eval();
    let g = trained.predictive_gate.as_ref().unwrap();
    assert!(
        g.p3.gamma
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .chain(g.p4.gamma.to_vec::<f32>().unwrap())
            .chain(g.p5.gamma.to_vec::<f32>().unwrap())
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            > 1e-4
    );

    let loader = SequenceLoader::new(
        occ_ds,
        SequenceLoaderConfig {
            batch_size: 8,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            shuffle: false,
            load_boxes: true,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    let batch = loader.epoch(0).next().unwrap().unwrap();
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
                let (x1, y1) = (
                    ((fb.cx - fb.w * 0.5) * 32.0).clamp(0.0, 32.0),
                    ((fb.cy - fb.h * 0.5) * 32.0).clamp(0.0, 32.0),
                );
                let (x2, y2) = (
                    ((fb.cx + fb.w * 0.5) * 32.0).clamp(0.0, 32.0),
                    ((fb.cy + fb.h * 0.5) * 32.0).clamp(0.0, 32.0),
                );
                if x2 > x1 && y2 > y1 {
                    it.boxes.push(Xyxy::new(x1, y1, x2, y2));
                    it.labels.push(fb.class_id);
                }
            }
            it
        })
        .collect();
    {
        let _ng = no_grad();
        let prior = trained
            .predict_velocity_omni(
                &Tensor::zeros([b, c, h, w]),
                &Tensor::from_vec(ctx_buf, [b, 2 * c, h, w]).unwrap(),
                &Tensor::zeros([b]),
                &Tensor::zeros([b]),
                &Tensor::from_vec(act_buf, [b, 2]).unwrap(),
                None,
                None,
                true,
            )
            .unwrap()
            .future_pyramid
            .unwrap();
        let x_occ = Tensor::zeros_with([b, c, h, w], DType::F32, Device::Cpu).unwrap();
        let (h_st, _, _) = trained.forward_vision(&x_occ).unwrap();
        let (h_tm, _, _) = trained.forward_vision_with_prior(&x_occ, &prior).unwrap();
        let lcfg = LossConfig::default();
        let l_st =
            detection_loss(&h_st.box_raw, &h_st.cls_raw, &h_st.anchors, &targets, &lcfg).unwrap().total_value;
        let l_tm =
            detection_loss(&h_tm.box_raw, &h_tm.cls_raw, &h_tm.anchors, &targets, &lcfg).unwrap().total_value;
        assert!(l_tm < l_st, "temporal prior ({l_tm}) must beat stateless ({l_st}) under blackout");
    }
}

#[test]
fn vision_only_convergence_and_class_order() {
    const EPOCHS: u32 = 6;
    let vdir = TestDir::new("omni-visonly-ds");
    let (vtrain, vval, vmcfg) = make_tiny_vision_ds(&vdir, 10, 32, 31);
    let mut vtr = new_vision_tr(
        vmcfg.clone(),
        2,
        vtrain.clone(),
        Some(vval),
        OmniTrainConfig {
            lr0: 4e-3,
            warmup_epochs: 1.0,
            lr_min_ratio: 0.2,
            grad_clip: 5.0,
            use_ema: true,
            val_every: EPOCHS / 2,
            objective: OmniObjectiveConfig {
                loss_cfg: LossConfig::default(),
                ..OmniObjectiveConfig::default()
            },
            ..vision_cfg(EPOCHS, 4, 21)
        },
        None,
    )
    .unwrap();
    let vsum = vtr.run(None, None).unwrap();
    assert!(vsum.best_val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0));
    assert_eq!(vsum.epoch_reports.len(), EPOCHS as usize);
    let (v_first, v_last) =
        (vsum.epoch_reports[0].train_loss.det, vsum.epoch_reports.last().unwrap().train_loss.det);
    assert!(
        v_last < v_first * 0.85 && vsum.final_train_loss.flow == 0.0,
        "VisionOnly det loss did not decrease: first={v_first} last={v_last} flow={}",
        vsum.final_train_loss.flow
    );

    let mut vsw = vmcfg.class_names.clone();
    vsw.swap(0, 1);
    assert!(new_vision_tr(vmcfg.with_class_names(vsw), 3, vtrain, None, vision_cfg(1, 2, 1), None).is_err());
}

#[test]
fn self_supervised_convergence_and_joint_box_requirements() {
    const EPOCHS: u32 = 8;
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true);
    let ss_dir = TestDir::new("omni-selfsup-ds");
    let ss_ds = make_arena_world_ds(&ss_dir, 1, 6, false, 88);
    // Joint rejects unboxed world dataset & swapped class order.
    assert!(new_world_tr(mcfg.clone(), 1, ss_ds.clone(), None, joint_cfg(1, 2, 1), None).is_err());
    let mut sw = mcfg.class_names.clone();
    sw.swap(0, 1);
    let sw_dir = TestDir::new("omni-sw");
    assert!(
        new_world_tr(
            mcfg.clone().with_class_names(sw),
            2,
            make_arena_world_ds(&sw_dir, 2, 4, true, 62),
            None,
            joint_cfg(1, 2, 1),
            None
        )
        .is_err()
    );
    let mut ss_tr = new_world_tr(
        mcfg,
        3,
        ss_ds,
        None,
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            lr0: 3e-3,
            warmup_epochs: 1.0,
            objective: OmniObjectiveConfig {
                t_zero_prob: 1.0,
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                obj_flow_weight: 3.0,
                future_feat_weight: 0.15,
                ..OmniObjectiveConfig::default()
            },
            ..joint_cfg(EPOCHS, 2, 9)
        },
        None,
    )
    .unwrap();
    let sssum = ss_tr.run(None, None).unwrap();
    assert_eq!(sssum.epoch_reports.len(), EPOCHS as usize);
    assert!(
        sssum.epoch_reports.last().unwrap().train_loss.flow < sssum.epoch_reports[0].train_loss.flow
            && sssum.final_train_loss.det == 0.0
            && sssum.final_train_loss.future_feat > 0.0
    );
    let trained_ss = ss_tr.into_model();
    let mut rng = Rng::seed(4);
    let (ol, _) =
        OmniObjective::new(OmniObjectiveConfig { t_zero_prob: 1.0, ..OmniObjectiveConfig::default() })
            .unwrap()
            .compute_world_self_supervised_step(
                &trained_ss,
                None,
                &Tensor::randn([2, 3, 32, 32], 0.0, 0.3, &mut rng),
                &Tensor::randn([2, 6, 32, 32], 0.0, 0.3, &mut rng),
                &Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap(),
                None,
                None,
                None,
                &mut rng,
            )
            .unwrap();
    assert!(ol.is_finite() && ol.det == 0.0 && ol.flow > 0.0);
}

#[test]
fn adamw_bptt_self_forcing_perceptual_resume() {
    check_world_resume("adamw-bptt-sf", WorldOptimizerChoice::AdamW, bptt_config(0.2));
}

#[test]
fn musgd_bptt_self_forcing_resume() {
    check_world_resume("musgd-bptt-sf", WorldOptimizerChoice::MuSgd, bptt_config(0.0));
}

fn bptt_config(perceptual_loss_weight: f32) -> OmniTrainConfig {
    OmniTrainConfig {
        bptt_steps: 2,
        self_forcing_prob: 0.8,
        self_forcing_steps: 1,
        self_forcing_ramp_epochs: 1,
        context_noise_std: 0.05,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.25,
            cfg_drop_prob: 0.1,
            temporal_corrupt_prob: 0.4,
            perceptual_loss_weight,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(2, 2, 77)
    }
}

#[test]
fn sota_v2_adaptive_balance_resume() {
    check_world_resume(
        "sota-v2-adapt",
        WorldOptimizerChoice::AdamW,
        OmniTrainConfig {
            adaptive_task_balance: true,
            objective: OmniObjectiveConfig::sota_v2(),
            ..joint_cfg(2, 4, 77)
        },
    );
}

fn check_world_resume(tag: &str, optimizer: WorldOptimizerChoice, cfg: OmniTrainConfig) {
    let ds_dir = TestDir::new("omni-resume-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 55);
    let mcfg = tiny_arena_model_cfg(2, 8);
    let adaptive_task_balance = cfg.adaptive_task_balance;
    let cfg = OmniTrainConfig {
        optimizer,
        weight_decay: 1e-2,
        // Four BPTT batches per epoch. Warm up for one update, then ramp
        // Self-Forcing across the checkpoint and reach 0.8 in epoch two.
        warmup_epochs: 0.25,
        lr_min_ratio: 0.1,
        grad_clip: 2.0,
        use_ema: true,
        ..cfg
    };
    let run_b = TestDir::new(&format!("omni-res-{tag}"));
    let mut ta = new_world_tr(mcfg.clone(), 999, train_ds.clone(), None, cfg.clone(), None).unwrap();
    let sum_a = ta.run(None, None).unwrap();

    let mcfg_copy = mcfg.clone();
    let mut tb1 = new_world_tr(mcfg, 999, train_ds.clone(), None, cfg.clone(), Some(&run_b)).unwrap();
    let sum_b1 = run_until_epoch(&mut tb1, 1);
    assert!(sum_b1.stopped && sum_b1.epochs_completed == 1);
    assert_eq!(sum_b1.steps_completed, tb1.batches_per_epoch() as u64);
    if cfg.bptt_steps == 2 {
        assert_eq!(sum_b1.steps_completed, 4);
        assert_eq!(cfg.warmup_iters(sum_b1.steps_completed), 1);
    }
    if adaptive_task_balance {
        assert_ne!(tb1.task_balance_det_scale(), 1.0);
    }
    drop(tb1);

    let ckpt = run_b.path().join("weights/last.folo");
    if adaptive_task_balance {
        let mut bad = cfg.clone();
        bad.adaptive_task_balance = false;
        assert!(OmniTrainer::resume_with_config(&ckpt, bad, train_ds.clone(), None, None).is_err());
    }
    let mut tb2 =
        OmniTrainer::resume(&ckpt, train_ds.clone(), None, Some(run_b.path().to_path_buf())).unwrap();
    let sum_b2 = tb2.run(None, None).unwrap();
    assert_eq!(sum_b2.steps_completed, sum_a.steps_completed);
    assert_eq!(sum_a.epoch_reports.len(), 2);
    assert_eq!(sum_b1.epoch_reports.len(), 1);
    assert_eq!(sum_b2.epoch_reports.len(), 1);
    assert_eq!(sum_b2.steps_completed, 2 * sum_b1.steps_completed);
    if cfg.self_forcing_prob > 0.0 {
        let mut no_sf_cfg = cfg.clone();
        no_sf_cfg.self_forcing_prob = 0.0;
        let sum_no_sf =
            new_world_tr(mcfg_copy, 999, train_ds, None, no_sf_cfg, None).unwrap().run(None, None).unwrap();
        assert_ne!(
            sum_a.epoch_reports[0].train_loss.total.to_bits(),
            sum_no_sf.epoch_reports[0].train_loss.total.to_bits(),
            "{tag} Self-Forcing must take effect before checkpoint"
        );
        assert_ne!(
            sum_b2.epoch_reports[0].train_loss.total.to_bits(),
            sum_no_sf.epoch_reports[1].train_loss.total.to_bits(),
            "{tag} Self-Forcing must take effect after checkpoint"
        );
    }
    for (a, b) in sum_a.epoch_reports.iter().zip(sum_b1.epoch_reports.iter().chain(&sum_b2.epoch_reports)) {
        assert_eq!(a.epoch, b.epoch);
        let (la, lb) = (a.train_loss, b.train_loss);
        assert!(la.is_finite() && lb.is_finite());
        assert_eq!(la.total.to_bits(), lb.total.to_bits(), "{tag} ep {}", a.epoch);
        assert_eq!(la.flow.to_bits(), lb.flow.to_bits());
        assert_eq!(la.det.to_bits(), lb.det.to_bits());
        assert_eq!(la.future_det.to_bits(), lb.future_det.to_bits());
        assert_eq!(la.temporal_det.to_bits(), lb.temporal_det.to_bits());
        assert_eq!(la.perceptual.to_bits(), lb.perceptual.to_bits());
        assert_eq!(la.straightness.to_bits(), lb.straightness.to_bits());
        assert_eq!(la.shortcut.to_bits(), lb.shortcut.to_bits());
        if cfg.objective.perceptual_loss_weight > 0.0 {
            assert!(la.perceptual > 0.0);
        }
        if adaptive_task_balance {
            assert!(la.straightness > 0.0);
        }
    }
    if adaptive_task_balance {
        assert_eq!(ta.task_balance_det_scale().to_bits(), tb2.task_balance_det_scale().to_bits());
        assert!((0.5..=2.5).contains(&ta.task_balance_det_scale()));
    }
    assert_models_bit_identical(ta.model(), tb2.model(), &format!("{tag} live"));
    assert_models_bit_identical(ta.ema_model().unwrap(), tb2.ema_model().unwrap(), &format!("{tag} ema"));
}

#[test]
fn vision_only_resume_preserves_best_val_det_loss() {
    let vdir = TestDir::new("omni-vis-res-ds");
    let vrun = TestDir::new("omni-vis-res-run");
    let (vtrain, vval, vmcfg) = make_tiny_vision_ds(&vdir, 6, 32, 81);
    let base_cfg = OmniTrainConfig {
        lr0: 2e-3,
        warmup_epochs: 0.5,
        val_every: 1,
        use_ema: true,
        ..vision_cfg(2, 4, 83)
    };
    let mut vt1 =
        new_vision_tr(vmcfg, 82, vtrain.clone(), Some(vval.clone()), base_cfg.clone(), Some(&vrun)).unwrap();
    let ep1_vdet = run_until_epoch(&mut vt1, 1).best_val_det_loss.unwrap();
    drop(vt1);
    let mut vt2 = resume_vis_cfg(
        vrun.path().join("weights/last.folo"),
        OmniTrainConfig { epochs: 3, val_every: 0, ..base_cfg },
        vtrain,
        Some(vval),
        Some(&vrun),
    );
    let s2 = vt2.run(None, None).unwrap();
    assert_eq!(s2.best_val_det_loss.map(f32::to_bits), Some(ep1_vdet.to_bits()));
}

#[test]
fn gpu_f16_amp_sota_v2_perceptual_bptt_and_gate_smoke() {
    let Some(gpu_dev) = common::gpu() else { return };
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };

    let ds_dir = TestDir::new("omni-gpu-amp-ds");
    let val_dir = TestDir::new("omni-gpu-amp-val");
    // Six BPTT windows give one full accumulation and one tail per epoch.
    let train_ds = make_arena_world_ds(&ds_dir, 2, 4, true, 8701);
    let val_ds = make_arena_world_ds(&val_dir, 1, 4, true, 8702);
    let mcfg = tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true);
    let model = new_model(mcfg, 8703);
    let ema_check =
        ModelEma::with_power(model.clone_weights().unwrap(), &model, EmaPowerConfig::new(0.0)).unwrap();
    assert!(!ema_check.module().encoder.parameters().iter().any(Tensor::requires_grad));

    let cfg = OmniTrainConfig {
        epochs: 2,
        batch_size: 2,
        grad_accum_steps: 2,
        weight_decay: 1e-2,
        grad_clip: 5.0,
        use_ema: true,
        amp: ctx.caps().shader_f16,
        bptt_steps: 2,
        self_forcing_prob: 0.5,
        self_forcing_ramp_epochs: 0,
        context_noise_std: 0.05,
        adaptive_task_balance: true,
        val_every: 1,
        val_episodes: 1,
        val_horizon: 2,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        device: gpu_dev,
        objective: OmniObjectiveConfig::sota_v2(),
        ..joint_cfg(2, 2, 8704)
    };
    let mut trainer = OmniTrainer::new_world(model, train_ds, Some(val_ds), cfg, None).unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert!(sum.epochs_completed == 2 && sum.steps_completed > 0 && sum.final_train_loss.is_finite());
    assert!(sum.final_train_loss.straightness > 0.0 && sum.final_train_loss.perceptual > 0.0);
    assert!((0.5..=2.5).contains(&trainer.task_balance_det_scale()));
    assert!(sum.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite));
    for nt in trainer.model().named_tensors().into_iter().chain(trainer.ema_model().unwrap().named_tensors())
    {
        assert!(common::to_cpu_f32(&nt.tensor).iter().all(|v| v.is_finite()), "non-finite {}", nt.name);
    }
    let gate_g = common::to_cpu_f32(&trainer.model().predictive_gate.as_ref().unwrap().p3.gamma);
    assert!(gate_g.iter().all(|v| v.is_finite()) && gate_g.iter().any(|v| v.abs() > 0.0));
}

/// Manual GPU acceptance benchmark comparing `OmniObjectiveConfig::default()` vs `sota()`.
#[test]
#[ignore = "manual GPU acceptance benchmark comparing baseline vs OmniObjectiveConfig::sota()"]
fn gpu_breakout_baseline_vs_sota_convergence_check() {
    use folo_data::world::Action;
    use folo_omni::{OmniRolloutEngine, TemporalDetectEngine};
    use folo_vision::metrics::{Evaluator, Truth};
    use folo_vision::nms::NmsConfig;
    use folo_world::{RolloutEngine, WorldEvalConfig, WorldEvaluator};

    let Ok(dev) = folo_gpu::init() else { return };
    let (train_dir, val_dir) = (TestDir::new("omni-gpu-sota-train"), TestDir::new("omni-gpu-sota-val"));
    let mk = |dir: &TestDir, eps: usize, seed: u64| -> Arc<dyn WorldDataset> {
        write_world_synth(
            &WorldSynthConfig {
                environment: "breakout".into(),
                episodes: eps,
                val_fraction: 0.0,
                resolution: [64, 64],
                max_steps: 24,
                seed,
                include_boxes: true,
                ..WorldSynthConfig::default()
            },
            dir.path(),
        )
        .unwrap();
        Arc::new(open_world(dir.path()).unwrap().train)
    };
    let (train_ds, val_ds) = (mk(&train_dir, 24, 9101), mk(&val_dir, 6, 9102));
    let val_boxes = val_ds.load_boxes().unwrap().unwrap();
    let classes: Vec<String> =
        folo_data::world::env_entity_classes("breakout").unwrap().iter().map(|s| (*s).into()).collect();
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

    for (label, objective, best_metric) in [
        ("baseline", OmniObjectiveConfig::default(), OmniBestMetric::ValPsnr),
        ("sota", OmniObjectiveConfig::sota(), OmniBestMetric::joint_balanced()),
    ] {
        let mcfg = OmniModelConfig::new(
            OmniScale::Nano,
            [64, 64],
            classes.len(),
            4,
            WorldActionConfig::from_action_space(train_ds.action_space()).unwrap(),
        )
        .with_class_names(classes.clone())
        .with_reward_done(true);
        let sample = SampleConfig { num_steps: 2, ..SampleConfig::default() };
        let tcfg = OmniTrainConfig {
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
            sample,
            cache_ram: true,
            device: dev,
            objective,
            ..joint_cfg(10, 16, 9104)
        };
        let t0 = std::time::Instant::now();
        let mut tr = OmniTrainer::new_world(
            FoloOmniModel::new(mcfg, &mut Rng::seed(9103)).unwrap(),
            train_ds.clone(),
            Some(val_ds.clone()),
            tcfg,
            None,
        )
        .unwrap();
        let sum = tr.run(None, None).unwrap();
        let best = tr.into_best_model().unwrap();
        let mut w_eng = RolloutEngine::new(best.clone_weights().unwrap(), sample, 7).unwrap();
        let w_eval = WorldEvaluator::evaluate_dataset(
            &mut w_eng,
            val_ds.as_ref(),
            &WorldEvalConfig {
                sample,
                horizon: 8,
                max_episodes: 6,
                counterfactual_pairs: 2,
                counterfactual_horizon: 4,
                seed: 7,
                ..WorldEvalConfig::default()
            },
        )
        .unwrap();
        let nms = NmsConfig::val();
        let (mut ev_c, mut ev_1, mut ev_4, mut ev_on, mut ev_off) = (
            Evaluator::new(classes.len()),
            Evaluator::new(classes.len()),
            Evaluator::new(classes.len()),
            Evaluator::new(classes.len()),
            Evaluator::new(classes.len()),
        );
        let black = Image::new(64, 64, [0, 0, 0]);
        let mut td_on = TemporalDetectEngine::new(best.clone_weights().unwrap(), nms.clone(), 0.5)
            .unwrap()
            .with_predictive_fusion(true);
        let mut td_off = TemporalDetectEngine::new(best.clone_weights().unwrap(), nms.clone(), 0.5)
            .unwrap()
            .with_predictive_fusion(false);
        let mut r_eng = OmniRolloutEngine::new(best.clone_weights().unwrap(), sample, 11).unwrap();
        for ep in 0..val_ds.len() {
            let eb = &val_boxes.episodes[val_ds.episode_id(ep)];
            let tr = val_ds.get_transitions(ep).unwrap();
            let fs: Vec<Image> =
                (0..val_ds.episode_len(ep)).map(|i| val_ds.get_frame(ep, i).unwrap()).collect();
            for fi in 4..16.min(fs.len()) {
                ev_c.add_image(&best.detect_image(&fs[fi], &nms, 0.5).unwrap(), &to_truths(&eb[fi]));
            }
            if fs.len() >= 9 {
                r_eng.reset_frames(&fs[0..4], Some(11 + ep as u64)).unwrap();
                for hs in 1..=4 {
                    let step = r_eng.step(&Action::Discrete(tr.actions_discrete[3 + hs - 1])).unwrap();
                    if hs == 1 {
                        ev_1.add_image(
                            &step.anticipated_detections(r_eng.model(), &nms, 0.5).unwrap(),
                            &to_truths(&eb[4]),
                        );
                    }
                    if hs == 4 {
                        ev_4.add_image(
                            &step.anticipated_detections(r_eng.model(), &nms, 0.5).unwrap(),
                            &to_truths(&eb[7]),
                        );
                    }
                }
            }
            if fs.len() >= 10 {
                let _ = td_on.reset(&fs[0], 11 + ep as u64).unwrap();
                let _ = td_off.reset(&fs[0], 11 + ep as u64).unwrap();
                for fi in 1..6 {
                    let a = Action::Discrete(tr.actions_discrete[fi - 1]);
                    let _ = td_on.detect_next(&fs[fi], Some(&a)).unwrap();
                    let _ = td_off.detect_next(&fs[fi], Some(&a)).unwrap();
                }
                let _ = td_on.detect_next(&black, Some(&Action::Discrete(tr.actions_discrete[5]))).unwrap();
                let _ = td_off.detect_next(&black, Some(&Action::Discrete(tr.actions_discrete[5]))).unwrap();
                let gt7 = to_truths(&eb[7]);
                ev_on.add_image(
                    &td_on
                        .detect_next(&black, Some(&Action::Discrete(tr.actions_discrete[6])))
                        .unwrap()
                        .detections,
                    &gt7,
                );
                ev_off.add_image(
                    &td_off
                        .detect_next(&black, Some(&Action::Discrete(tr.actions_discrete[6])))
                        .unwrap()
                        .detections,
                    &gt7,
                );
            }
        }
        let psnrs: Vec<f32> = w_eval.report.rollout.iter().filter_map(|m| m.psnr).collect();
        let mean8 = if psnrs.is_empty() { 0.0 } else { psnrs.iter().sum::<f32>() / psnrs.len() as f32 };
        eprintln!(
            "[{label}] {:.1}s best={:?} psnr1={:.2} psnr8={:.2} clean={:.4} fp1={:.4} fp4={:.4} blk_off={:.4} blk_on={:.4}",
            t0.elapsed().as_secs_f64(),
            sum.best_epoch,
            w_eval.report.psnr_1step.unwrap_or(0.0),
            mean8,
            ev_c.compute().map50,
            ev_1.compute().map50,
            ev_4.compute().map50,
            ev_off.compute().map50,
            ev_on.compute().map50
        );
    }
}
