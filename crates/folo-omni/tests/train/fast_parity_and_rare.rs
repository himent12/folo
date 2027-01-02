//! Accelerated training pipeline parity tests (split-neck, ROI+rayon weight map, clean-row reuse,
//! zero-clone validation, BPTT/SF resume, GPU fused det & deferred `grad_accum`)
//! and `rare_class_oversample` + `run_steps` / skipped-step tests.

use folo_data::Split;
use folo_data::world::{SequenceLoader, SequenceLoaderConfig, render_object_mask};
use folo_world::{RolloutEngine, WorldEvalConfig, WorldEvaluator};

use crate::prelude::*;
use crate::{common, set_fields, *};

#[test]
fn split_neck_roi_clean_row_and_zero_clone_validation_parity() {
    // 1. OmniNeck::forward_p3_only & extract_perception_context bit-exact parity + grad parity.
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_reward_done(true);
    let model = new_model(mcfg, 501);
    let mut rng = Rng::seed(502);
    let (x_ref, x_fast) = {
        let base = randn([2, 3, 32, 32], 0.5, &mut rng);
        (base.clone().requires_grad_(), base.requires_grad_())
    };
    let full_n3 = model.neck.forward(&model.encoder.forward(&x_ref).unwrap()).unwrap().n3;
    let fast_n3 = model.neck.forward_p3_only(&model.encoder.forward(&x_fast).unwrap()).unwrap();
    common::assert_bits_eq(&full_n3, &fast_n3, "forward_p3_only");
    let w = randn(full_n3.dims(), 1.0, &mut rng);
    common::assert_bits_eq(
        full_n3.mul(&w).unwrap().sum_all().unwrap().backward().unwrap().get(&x_ref).unwrap(),
        fast_n3.mul(&w).unwrap().sum_all().unwrap().backward().unwrap().get(&x_fast).unwrap(),
        "p3 grad",
    );

    // 2. ROI+rayon build_object_weight_map parity vs render_object_mask (serial & parallel).
    for &(b, h, w, feather, obj_w) in &[(4usize, 32usize, 32usize, 2.0f32, 2.0f32), (8, 128, 128, 2.5, 2.0)] {
        let boxes: Vec<Vec<FrameBox>> = (0..b)
            .map(|bi| {
                if bi == 1 {
                    Vec::new()
                } else {
                    (0..3)
                        .map(|k| {
                            mk_box(
                                k as u32,
                                rng.uniform(-0.05, 1.05),
                                rng.uniform(-0.05, 1.05),
                                rng.uniform(0.02, 0.35),
                                rng.uniform(0.02, 0.35),
                            )
                        })
                        .collect()
                }
            })
            .collect();
        let got = f32_vec(&build_object_weight_map(&boxes, h, w, feather, obj_w, Device::Cpu).unwrap());
        let (mut exp, mut sum) = (Vec::with_capacity(b * h * w), 0.0f64);
        for sb in &boxes {
            if sb.is_empty() {
                exp.extend(std::iter::repeat_n(1.0f32, h * w));
                sum += (h * w) as f64;
            } else {
                for m in render_object_mask(sb, w, h, feather) {
                    let v = 1.0 + obj_w * m.clamp(0.0, 1.0);
                    exp.push(v);
                    sum += v as f64;
                }
            }
        }
        let inv = (1.0 / (sum / (b * h * w) as f64).max(1e-6)) as f32;
        exp.iter_mut().for_each(|v| *v *= inv);
        assert!(got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-6);
    }

    // 3. Clean-row target_neck reuse parity across corrupt_prob {0.0, 0.5, 1.0}.
    perturb_zero_inits(&model, 522);
    let (x1, ctx, act, mem) = step_inputs(4, 2, 8, &mut rng);
    let boxes = tiny_boxes(&[
        (0, 0.4, 0.4, 0.25, 0.25),
        (1, 0.6, 0.5, 0.25, 0.25),
        (2, 0.3, 0.7, 0.20, 0.20),
        (3, 0.7, 0.3, 0.22, 0.22),
    ]);
    let step = |cp: f32, tw: f32| {
        let cfg = set_fields!(OmniObjectiveConfig::default(); t_zero_prob = 0.0, logit_mean = 0.0, logit_std = 0.8, context_noise_prob = 0.25, cfg_drop_prob = 0.1, future_feat_weight = 0.25, future_det_weight = 0.2, temporal_corrupt_prob = cp, temporal_det_weight = tw);
        joint_step_opt(
            &OmniObjective::new(cfg).unwrap(),
            &model,
            None,
            &x1,
            &ctx,
            &act,
            Some(&boxes),
            mem.as_ref(),
            524,
        )
        .unwrap()
    };
    let rl = step(0.0, 0.0);
    for cp in [0.0f32, 0.5, 1.0] {
        let ol = step(cp, 0.15);
        assert!(
            ol.is_finite()
                && (ol.future_feat - rl.future_feat).abs() < 1e-5
                && (ol.future_det - rl.future_det).abs() < 1e-5
        );
        let gs = ol.total.backward().unwrap();
        assert_param_grads_nonzero(
            &model,
            &gs,
            &["encoder.stem_conv.conv.weight", "predictive_gate.p3.gamma", "dynamics.out_conv.weight"],
            1e-8,
        );
    }

    // 4. Zero-clone validation PSNR parity vs RolloutEngine + latent color_feedback guard.
    let vdir = TestDir::new("omni-fast-val-ds");
    let (v_tr, v_va) = make_arena_train_val_ds(&vdir, 6, 4, 531);
    let sample =
        SampleConfig::new(OdeSolver::Euler, 1).with_context_noise_level(0.5).with_color_feedback(true);
    let cfg = set_fields!(joint_cfg(1, 2, 535); use_ema = true, val_every = 1, val_episodes = 3, val_horizon = 3, sample = sample);
    let mut tr =
        new_world_tr(tiny_arena_model_cfg(2, 0), 534, v_tr, Some(v_va.clone()), cfg.clone(), None).unwrap();
    let got = run_epoch(&mut tr, 0).val_psnr_1step.unwrap();
    assert!(tr.model().is_training());
    let mut eng = RolloutEngine::new(
        clone_eval_on(tr.ema_model().unwrap(), Device::Cpu, DType::F32),
        cfg.sample,
        cfg.seed ^ 0xE7A1,
    )
    .unwrap();
    let wcfg = set_fields!(WorldEvalConfig::default(); sample = cfg.sample, horizon = 3, max_episodes = 3, counterfactual_pairs = 0, counterfactual_horizon = 1, entity_color_tol = 36, seed = cfg.seed ^ 0xE7A2);
    let want =
        WorldEvaluator::evaluate_dataset(&mut eng, v_va.as_ref(), &wcfg).unwrap().report.psnr_1step.unwrap();
    assert!((got - want).abs() < 1e-4);
    let mut lat_tcfg = joint_cfg(1, 2, 535);
    lat_tcfg.sample = lat_tcfg.sample.with_color_feedback(true);
    assert!(lat_tcfg.validate(&crate::tiny_latent_arena_cfg()).is_err());
}

#[test]
fn bptt_self_forcing_resume_grad_accum_and_gpu_fused_det_parity() {
    // 1. Multi-step Self-Forcing resume + grad_accum_steps=usize::MAX guard.
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_reward_done(true);
    let bdir = TestDir::new("omni-bptt-sf-ds");
    let bds = make_arena_world_ds(&bdir, 1, 5, true, 541);
    let rb = TestDir::new("omni-bptt-sf-run");
    let cfg = set_fields!(joint_cfg(2, 3, 542);
        weight_decay = 1e-2, use_ema = true, bptt_steps = 1, self_forcing_prob = 1.0,
        self_forcing_steps = 2, self_forcing_ramp_epochs = 0,
        objective.t_zero_prob = 0.25, objective.context_noise_prob = 0.25, objective.temporal_corrupt_prob = 0.5,
    );
    let sa = new_world_tr(mcfg.clone(), 543, bds.clone(), None, cfg.clone(), None)
        .unwrap()
        .run(None, None)
        .unwrap();
    let mut tb1 = new_world_tr(mcfg, 543, bds.clone(), None, cfg, Some(&rb)).unwrap();
    tb1.train_epoch(0, None).unwrap();
    assert!(tb1.self_forcing_replacements() > 0);
    drop(tb1);
    let sb2 = resume_world(rb.join("weights/last.folo"), bds, None, Some(&rb)).run(None, None).unwrap();
    assert_eq!(
        (sa.final_train_loss.total.to_bits(), sa.final_train_loss.det.to_bits()),
        (sb2.final_train_loss.total.to_bits(), sb2.final_train_loss.det.to_bits())
    );

    let gdir = TestDir::new("omni-ga-max");
    let (gds, _, gmcfg) = make_tiny_vision_ds(&gdir, 2, 32, 561);
    let grep = new_vision_tr(
        gmcfg,
        562,
        gds,
        None,
        OmniTrainConfig { grad_accum_steps: usize::MAX, ..vision_cfg(1, 4, 563) },
        None,
    )
    .unwrap()
    .train_epoch(0, None)
    .unwrap()
    .unwrap();
    assert!(grep.steps_completed == 1 && grep.train_loss.is_finite());

    // 2. GPU fused det loss parity vs CPU.
    let Some(gpu_dev) = common::gpu() else { return };
    let model_cpu =
        new_model(tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true), 551);
    perturb_zero_inits(&model_cpu, 552);
    let mut model_gpu = clone_w(&model_cpu);
    model_gpu.to_device(gpu_dev).unwrap();
    let mut rng = Rng::seed(553);
    let (x1, cx, act, mem) = step_inputs(4, 2, 8, &mut rng);
    let mut boxes =
        tiny_boxes(&[(0, 0.4, 0.4, 0.25, 0.25), (1, 0.6, 0.5, 0.25, 0.25), (2, 0.5, 0.6, 0.20, 0.20)]);
    boxes.push(Vec::new());
    let obj = OmniObjective::new(set_fields!(clean_obj_cfg(); t_zero_prob = 0.0, logit_mean = 0.0, logit_std = 1.0, temporal_corrupt_prob = 0.5)).unwrap();
    let step_on = |m: &FoloOmniModel, dev: Device| {
        let mv = |t: &Tensor| t.to_device(dev).unwrap();
        joint_step_opt(
            &obj,
            m,
            None,
            &mv(&x1),
            &mv(&cx),
            &mv(&act),
            Some(&boxes),
            Some(&mv(mem.as_ref().unwrap())),
            554,
        )
        .unwrap()
    };
    let (lc, lg) = (step_on(&model_cpu, Device::Cpu), step_on(&model_gpu, gpu_dev));
    for (a, b) in [
        (lc.total_value, lg.total_value),
        (lc.flow, lg.flow),
        (lc.det, lg.det),
        (lc.future_det, lg.future_det),
        (lc.temporal_det, lg.temporal_det),
    ] {
        assert!((a - b).abs() < 5e-3, "GPU vs CPU mismatch: {a} vs {b}");
    }
}

#[test]
fn rare_class_oversample_worker_determinism_resume_run_steps_and_nan_skip() {
    let bx = |c: u32| mk_box(c, 0.5, 0.5, 0.25, 0.25);
    let mk_ds = |split,
                 eps,
                 frames,
                 cls: &[&str],
                 f: fn(usize, usize) -> Vec<FrameBox>|
     -> Arc<dyn WorldDataset> {
        Arc::new(imbalanced_world_ds(split, eps, frames, cls.iter().map(|&s| s.into()).collect(), false, f))
    };

    // 1. Minority boost, worker determinism, and Val/Test no-op.
    let ds = mk_ds(Split::Train, 10, 8, &["vehicle", "cyclist", "pedestrian"], |ep, fi| {
        let mut out = vec![mk_box(0, 0.5, 0.5, 0.25, 0.25)];
        if (2..7).contains(&ep) && fi < 6 {
            out.push(mk_box(1, 0.5, 0.5, 0.25, 0.25));
        }
        if (ep == 0 || ep == 1) && fi == 4 {
            out.push(mk_box(2, 0.5, 0.5, 0.25, 0.25));
        }
        out
    });
    assert!(SequenceLoader::new(ds.clone(), set_fields!(SequenceLoaderConfig::default(); size = [32, 32], load_boxes = true, rare_class_oversample = 0)).is_err());
    let base_cfg =
        set_fields!(seq_loader_cfg(4, true, 77); terminal_oversample = 1, rare_class_oversample = 1);
    let l1 = SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap();
    let l4a =
        SequenceLoader::new(ds.clone(), set_fields!(base_cfg.clone(); rare_class_oversample = 4)).unwrap();
    let l4p = SequenceLoader::new(ds, set_fields!(base_cfg.clone(); rare_class_oversample = 4, workers = 4))
        .unwrap();
    assert!(l4a.windows_per_epoch() > l1.windows_per_epoch());
    assert_eq!(
        l4a.epoch(2).map(|b| b.unwrap()).collect::<Vec<_>>(),
        l4p.epoch(2).map(|b| b.unwrap()).collect::<Vec<_>>()
    );
    let val_ds = mk_ds(Split::Val, 4, 6, &["v", "p"], |e, f| {
        if e == 0 && f == 2 {
            vec![mk_box(0, 0.5, 0.5, 0.25, 0.25), mk_box(1, 0.5, 0.5, 0.25, 0.25)]
        } else {
            vec![mk_box(0, 0.5, 0.5, 0.25, 0.25)]
        }
    });
    assert_eq!(
        SequenceLoader::new(val_ds.clone(), base_cfg.clone()).unwrap().windows_per_epoch(),
        SequenceLoader::new(val_ds, set_fields!(base_cfg; rare_class_oversample = 8))
            .unwrap()
            .windows_per_epoch()
    );

    // 2. Trainer resume + run_steps parity with accumulation & SF + NaN skip.
    let tds: Arc<dyn WorldDataset> = Arc::new(imbalanced_world_ds(
        Split::Train,
        2,
        6,
        vec!["veh".into(), "ped".into()],
        false,
        move |e, f| if e == 0 && f == 2 { vec![bx(0), bx(1)] } else { vec![bx(0)] },
    ));
    let mcfg = tiny_disc_cfg([32, 32], 2, 2, 4)
        .with_class_names(vec!["veh".into(), "ped".into()])
        .with_reward_done(false);
    let rcfg = |ros, ep| OmniTrainConfig {
        warmup_epochs: 0.5,
        use_ema: true,
        rare_class_oversample: ros,
        ..joint_cfg(ep, 3, 42)
    };
    let rb = TestDir::new("omni-ros-b");
    let mut tr4a = new_world_tr(mcfg.clone(), 7, tds.clone(), None, rcfg(4, 2), None).unwrap();
    let sum_a = tr4a.run(None, None).unwrap();
    let mut tr4b1 = new_world_tr(mcfg.clone(), 7, tds.clone(), None, rcfg(4, 2), Some(&rb)).unwrap();
    assert!(run_until_epoch(&mut tr4b1, 1).stopped);
    drop(tr4b1);
    let ckpt = rb.join("weights/last.folo");
    assert!(OmniTrainer::resume_with_config(&ckpt, rcfg(1, 2), tds.clone(), None, None).is_err());
    let mut tr4b2 = resume_world(&ckpt, tds.clone(), None, Some(&rb));
    assert_eq!(
        tr4b2.run(None, None).unwrap().final_train_loss.total.to_bits(),
        sum_a.final_train_loss.total.to_bits()
    );
    assert_eq!(tensor_bits_map(tr4a.model()), tensor_bits_map(tr4b2.model()));

    let ga_cfg = set_fields!(rcfg(4, 1); grad_accum_steps = 2, self_forcing_prob = 0.5, self_forcing_steps = 1, warmup_epochs = 0.0, self_forcing_ramp_epochs = 0);
    let (mut tr_ep, mut tr_st) = (
        new_world_tr(mcfg.clone(), 9, tds.clone(), None, ga_cfg.clone(), None).unwrap(),
        new_world_tr(mcfg.clone(), 9, tds.clone(), None, ga_cfg, None).unwrap(),
    );
    let ep_r = tr_ep.train_epoch(0, None).unwrap().unwrap();
    let st_o = tr_st.run_steps(3, None, None).unwrap();
    assert_eq!((ep_r.steps_completed, st_o.steps_taken, st_o.epochs_completed), (3, 3, 1));
    assert_eq!(tensor_bits_map(tr_ep.model()), tensor_bits_map(tr_st.model()));

    let nan_m = new_model(mcfg, 11);
    corrupt_tensor_nan(&nan_m, |n| n == "encoder.stem_conv.conv.weight");
    let nst = OmniTrainer::new_world(nan_m, tds, None, joint_cfg(1, 3, 11), None)
        .unwrap()
        .run_steps(1, None, None)
        .unwrap();
    assert!(nst.steps_taken == 1 && nst.steps_skipped == 1 && nst.steps_completed == 0);
}
