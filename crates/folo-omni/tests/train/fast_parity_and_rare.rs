//! Accelerated training pipeline parity tests (split-neck, ROI+rayon weight map, clean-row reuse,
//! subset decoder, zero-clone validation, BPTT/SF resume, GPU fused det & deferred `grad_accum`)
//! and `rare_class_oversample` + `run_steps` / skipped-step tests.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::Split;
use folo_data::world::{
    FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldDataset, render_object_mask,
};
use folo_nn::Module;
use folo_omni::{OmniObjective, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer, build_object_weight_map};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldEvalConfig, WorldEvaluator};

use crate::{
    ImbalancedWorldDs, assert_grad_nonzero, common, corrupt_tensor_nan, find_param, joint_cfg,
    joint_step_opt, make_arena_train_val_ds, make_arena_world_ds, make_tiny_vision_ds, mk_box, new_model,
    new_vision_tr, new_world_tr, perturb_zero_inits, run_until_epoch, tensor_bits_map, tiny_arena_model_cfg,
    tiny_disc_cfg, vision_cfg,
};

#[test]
fn split_neck_roi_and_clean_row_reuse_parity() {
    // 1. OmniNeck::forward_p3_only & extract_perception_context forward + grad parity vs full neck.
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_reward_done(true);
    let model = new_model(mcfg, 501);
    let mut rng = Rng::seed(502);
    let x_ref = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).requires_grad_();
    let x_fast = x_ref.detach().requires_grad_();
    let full_n3 = model.neck.forward(&model.encoder.forward(&x_ref).unwrap()).unwrap().n3;
    let fast_n3 = model.neck.forward_p3_only(&model.encoder.forward(&x_fast).unwrap()).unwrap();
    common::assert_bits_eq(&full_n3, &fast_n3, "forward_p3_only");
    let w = Tensor::randn(full_n3.dims(), 0.0, 1.0, &mut rng);
    let g_ref = full_n3.mul(&w).unwrap().sum_all().unwrap().backward().unwrap();
    let g_fast = fast_n3.mul(&w).unwrap().sum_all().unwrap().backward().unwrap();
    common::assert_bits_eq(g_ref.get(&x_ref).unwrap(), g_fast.get(&x_fast).unwrap(), "forward_p3_only grad");

    let ctx_in = Tensor::randn([3, 6, 32, 32], 0.0, 0.5, &mut rng);
    let fast_ctx = model.extract_perception_context(&ctx_in).unwrap();
    let pair = Tensor::cat(&[ctx_in.narrow(1, 0, 3).unwrap(), ctx_in.narrow(1, 3, 3).unwrap()], 0).unwrap();
    let np = model.neck.forward(&model.encoder.forward(&pair).unwrap()).unwrap();
    for (g, want) in [
        (&fast_ctx.n3, np.n3.narrow(0, 3, 3).unwrap()),
        (&fast_ctx.n4, np.n4.narrow(0, 3, 3).unwrap()),
        (&fast_ctx.n5, np.n5.narrow(0, 3, 3).unwrap()),
        (&fast_ctx.delta_n3, np.n3.narrow(0, 3, 3).unwrap().sub(&np.n3.narrow(0, 0, 3).unwrap()).unwrap()),
    ] {
        common::assert_close(g, &want, 1e-6, 0.0, "split-neck");
    }

    // 2. ROI + rayon build_object_weight_map parity vs render_object_mask (serial & parallel >= 65_536).
    for &(b, h, w, feather, obj_w) in
        &[(4usize, 32usize, 32usize, 2.0f32, 2.0f32), (4, 32, 32, 0.0, 1.5), (8, 128, 128, 2.5, 2.0)]
    {
        let boxes: Vec<Vec<FrameBox>> = (0..b)
            .map(|bi| {
                if bi == 1 {
                    Vec::new()
                } else {
                    (0..4)
                        .map(|k| FrameBox {
                            class_id: (k % 4) as u32,
                            cx: rng.uniform(-0.05, 1.05),
                            cy: rng.uniform(-0.05, 1.05),
                            w: rng.uniform(0.02, 0.35),
                            h: rng.uniform(0.02, 0.35),
                        })
                        .collect()
                }
            })
            .collect();
        let got = build_object_weight_map(&boxes, h, w, feather, obj_w, Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let mut exp = Vec::with_capacity(b * h * w);
        let mut sum = 0.0f64;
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
        for v in &mut exp {
            *v *= inv;
        }
        assert!(got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-6);
    }

    // 3. Clean-row target_neck reuse & subset decoder across logit_mean {-4, 0, 4} x corrupt_prob {0, 0.5, 1}.
    perturb_zero_inits(&model, 522);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let rew = Tensor::from_slice(&[0.2f32, -0.5, 1.0, 0.0], [4]).unwrap();
    let done = Tensor::from_vec(vec![0u8, 0, 1, 0], [4]).unwrap();
    let mem = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut rng);
    let boxes = vec![
        vec![mk_box(0, 0.4, 0.4, 0.25, 0.25)],
        vec![mk_box(1, 0.6, 0.5, 0.25, 0.25)],
        vec![mk_box(2, 0.3, 0.7, 0.20, 0.20)],
        vec![mk_box(3, 0.7, 0.3, 0.22, 0.22)],
    ];
    for &lm in &[-4.0f32, 0.0, 4.0] {
        let step = |cp: f32, tw: f32| {
            OmniObjective::new(OmniObjectiveConfig {
                t_zero_prob: 0.0,
                logit_mean: lm,
                logit_std: 0.8,
                context_noise_prob: 0.25,
                cfg_drop_prob: 0.1,
                future_feat_weight: 0.25,
                future_det_weight: 0.2,
                temporal_corrupt_prob: cp,
                temporal_det_weight: tw,
                ..OmniObjectiveConfig::default()
            })
            .unwrap()
            .compute_joint_step(
                &model,
                None,
                &x1,
                &ctx,
                &act,
                Some(&rew),
                Some(&done),
                Some(&boxes),
                Some(&boxes),
                Some(&mem),
                &mut Rng::seed(524),
            )
            .unwrap()
            .0
        };
        let rl = step(0.0, 0.0);
        for &cp in &[0.0f32, 0.5, 1.0] {
            let ol = step(cp, 0.15);
            assert!(
                ol.is_finite()
                    && (ol.future_feat - rl.future_feat).abs() < 1e-5
                    && (ol.future_det - rl.future_det).abs() < 1e-5
            );
            let gs = ol.total.backward().unwrap();
            for n in [
                "encoder.stem_conv.conv.weight",
                "neck.out3_proj.conv.weight",
                "predictive_gate.p3.gamma",
                "future_adapter.proj3.conv.weight",
                "dynamics.out_conv.weight",
            ] {
                assert_grad_nonzero(&gs, &find_param(&model, n), 1e-8, n);
            }
        }
    }
}

#[test]
fn zero_clone_validation_matches_world_evaluator_with_one_context_frame() {
    check_zero_clone_validation(1, SampleConfig::new(OdeSolver::Euler, 2));
}

#[test]
fn zero_clone_validation_matches_world_evaluator_with_two_context_frames() {
    check_zero_clone_validation(2, SampleConfig::new(OdeSolver::Euler, 2));
}

#[test]
fn zero_clone_validation_scores_corrected_pixels() {
    let sample =
        SampleConfig::new(OdeSolver::Euler, 1).with_context_noise_level(0.5).with_color_feedback(true);
    check_zero_clone_validation(2, sample);
    check_zero_clone_validation(2, sample.with_color_feedback(false).with_motion_feedback(true));
}

#[test]
fn latent_training_rejects_color_feedback_even_without_validation() {
    let mut cfg = joint_cfg(1, 2, 535);
    let model = crate::tiny_latent_arena_cfg();
    cfg.validate(&model).unwrap();
    cfg.sample = cfg.sample.with_color_feedback(true);
    let err = cfg.validate(&model).unwrap_err();
    assert!(err.to_string().contains("RGB pixel model"), "{err}");
}

fn check_zero_clone_validation(ctx_len: usize, sample: SampleConfig) {
    // Three validation episodes exercise the partial last batch. Keep the
    // full three-step reference rollout even with two context frames.
    let vdir = TestDir::new("omni-fast-val-ds");
    let (v_tr, v_va) = make_arena_train_val_ds(&vdir, 6, 4, 531);
    let cfg = OmniTrainConfig {
        use_ema: true,
        val_every: 1,
        val_episodes: 3,
        val_horizon: 3,
        sample,
        ..joint_cfg(1, 2, 535)
    };
    let mut tr = new_world_tr(
        tiny_arena_model_cfg(ctx_len, 0),
        532 + ctx_len as u64,
        v_tr,
        Some(v_va.clone()),
        cfg.clone(),
        None,
    )
    .unwrap();
    let got = tr.train_epoch(0, None).unwrap().unwrap().val_psnr_1step.unwrap();
    assert!(tr.model().is_training());
    let ev = tr.ema_model().unwrap().clone_weights().unwrap();
    ev.eval();
    let mut eng = RolloutEngine::new(ev, cfg.sample, cfg.seed ^ 0xE7A1).unwrap();
    let want = WorldEvaluator::evaluate_dataset(
        &mut eng,
        v_va.as_ref(),
        &WorldEvalConfig {
            sample: cfg.sample,
            horizon: 3,
            max_episodes: 3,
            counterfactual_pairs: 0,
            counterfactual_horizon: 1,
            entity_color_tol: 36,
            seed: cfg.seed ^ 0xE7A2,
            ..WorldEvalConfig::default()
        },
    )
    .unwrap()
    .report
    .psnr_1step
    .unwrap();
    assert!((got - want).abs() < 1e-4, "ctx={ctx_len}: {got} vs {want}");
}

#[test]
fn bptt_live_prev_n3_self_forcing_resume() {
    check_self_forcing_resume(2, 1);
}

#[test]
fn multi_step_self_forcing_resume() {
    check_self_forcing_resume(1, 2);
}

fn check_self_forcing_resume(bptt_steps: usize, sf_steps: usize) {
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_reward_done(true);
    let bdir = TestDir::new("omni-bptt-sf-ds");
    let bds = make_arena_world_ds(&bdir, 1, 5, true, 541);
    let rb = TestDir::new("omni-bptt-sf-run");
    let batch_size = if sf_steps >= 2 { 3 } else { 2 };
    let cfg = OmniTrainConfig {
        weight_decay: 1e-2,
        use_ema: true,
        bptt_steps,
        self_forcing_prob: 1.0,
        self_forcing_steps: sf_steps,
        self_forcing_ramp_epochs: 0,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.25,
            context_noise_prob: 0.25,
            temporal_corrupt_prob: 0.5,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(2, batch_size, 542)
    };
    let mut ta = new_world_tr(mcfg.clone(), 543, bds.clone(), None, cfg.clone(), None).unwrap();
    let sa = ta.run(None, None).unwrap();
    let mut tb1 = new_world_tr(mcfg, 543, bds.clone(), None, cfg, Some(&rb)).unwrap();
    tb1.train_epoch(0, None).unwrap();
    let tb1_sf = tb1.self_forcing_replacements();
    assert!(tb1_sf > 0);
    drop(tb1);
    let mut tb2 =
        OmniTrainer::resume(rb.path().join("weights/last.folo"), bds, None, Some(rb.path().to_path_buf()))
            .unwrap();
    let sb2 = tb2.run(None, None).unwrap();
    assert!(tb2.self_forcing_replacements() > 0);
    assert_eq!(ta.self_forcing_replacements(), tb1_sf + tb2.self_forcing_replacements());
    assert_eq!(sa.final_train_loss.total.to_bits(), sb2.final_train_loss.total.to_bits());
    assert_eq!(sa.final_train_loss.det.to_bits(), sb2.final_train_loss.det.to_bits());
}

#[test]
fn grad_accum_max_does_not_overflow() {
    let gdir = TestDir::new("omni-ga-max");
    let (gds, _, gmcfg) = make_tiny_vision_ds(&gdir, 2, 32, 561);
    let mut gtr = new_vision_tr(
        gmcfg,
        562,
        gds,
        None,
        OmniTrainConfig { grad_accum_steps: usize::MAX, ..vision_cfg(1, 4, 563) },
        None,
    )
    .unwrap();
    assert_eq!(gtr.batches_per_epoch(), 1);
    let grep = gtr.train_epoch(0, None).unwrap().unwrap();
    assert!(grep.steps_completed == 1 && grep.train_loss.is_finite());
}

#[test]
fn gpu_fused_det_loss_parity_and_deferred_grad_accum_smoke() {
    let Some(gpu_dev) = common::gpu() else { return };
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };

    let model_cpu =
        new_model(tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true), 551);
    perturb_zero_inits(&model_cpu, 552);
    let mut model_gpu = model_cpu.clone_weights().unwrap();
    model_gpu.to_device(gpu_dev).unwrap();

    let mut rng = Rng::seed(553);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let cx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let mem = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut rng);
    let boxes = vec![
        vec![mk_box(0, 0.4, 0.4, 0.25, 0.25)],
        vec![mk_box(1, 0.6, 0.5, 0.25, 0.25)],
        vec![mk_box(2, 0.5, 0.6, 0.20, 0.20)],
        vec![],
    ];
    let obj = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.0,
        logit_mean: 0.0,
        logit_std: 1.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        temporal_corrupt_prob: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let lc = joint_step_opt(&obj, &model_cpu, None, &x1, &cx, &act, Some(&boxes), Some(&mem), 554).unwrap();
    let lg = joint_step_opt(
        &obj,
        &model_gpu,
        None,
        &x1.to_device(gpu_dev).unwrap(),
        &cx.to_device(gpu_dev).unwrap(),
        &act.to_device(gpu_dev).unwrap(),
        Some(&boxes),
        Some(&mem.to_device(gpu_dev).unwrap()),
        554,
    )
    .unwrap();
    for (a, b) in [
        (lc.total_value, lg.total_value),
        (lc.flow, lg.flow),
        (lc.det, lg.det),
        (lc.future_feat, lg.future_feat),
        (lc.future_det, lg.future_det),
        (lc.temporal_det, lg.temporal_det),
    ] {
        assert!((a - b).abs() < 5e-3, "GPU vs CPU mismatch: {a} vs {b}");
    }

    let ds_dir = TestDir::new("omni-gpu-accum-ds");
    let (tr_ds, va_ds) = make_arena_train_val_ds(&ds_dir, 4, 4, 555);
    let cfg = OmniTrainConfig {
        grad_accum_steps: 2,
        use_ema: true,
        amp: ctx.caps().shader_f16,
        bptt_steps: 2,
        self_forcing_prob: 1.0,
        self_forcing_ramp_epochs: 0,
        val_every: 1,
        val_episodes: 2,
        val_horizon: 2,
        device: gpu_dev,
        ..joint_cfg(2, 2, 556)
    };
    let sum =
        OmniTrainer::new_world(model_gpu, tr_ds, Some(va_ds), cfg, None).unwrap().run(None, None).unwrap();
    assert!(
        sum.steps_completed > 0
            && sum.final_train_loss.is_finite()
            && sum.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite)
            && sum.epoch_reports[0].val_det_loss.is_some_and(f32::is_finite)
    );
}

#[test]
fn rare_class_oversample_loader_windows_and_worker_determinism() {
    let bx = |class_id: u32| mk_box(class_id, 0.5, 0.5, 0.25, 0.25);

    // Minority boost, worker determinism, non-Train guard, strided gap-frame
    // exclusion, balanced no-op, and max(term, rare) cap.
    let ds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDs::new(
        Split::Train,
        10,
        8,
        vec!["vehicle".into(), "cyclist".into(), "pedestrian".into()],
        false,
        |ep, fi| {
            let mut out = vec![bx(0)];
            if (2..7).contains(&ep) && fi < 6 {
                out.push(bx(1));
            }
            if (ep == 0 || ep == 1) && fi == 4 {
                out.push(bx(2));
            }
            out
        },
    ));
    for bad in [0usize, 17, usize::MAX] {
        assert!(
            SequenceLoader::new(
                ds.clone(),
                SequenceLoaderConfig {
                    size: [32, 32],
                    load_boxes: true,
                    rare_class_oversample: bad,
                    ..SequenceLoaderConfig::default()
                }
            )
            .is_err()
        );
    }
    let base_cfg = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 2,
        rollout_len: 1,
        frame_stride: 1,
        size: [32, 32],
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::AllWindows,
        normalize: FrameNormalize::NegOneToOne,
        workers: 0,
        shuffle: true,
        drop_last: false,
        seed: 77,
        terminal_oversample: 1,
        rare_class_oversample: 1,
        load_boxes: true,
        ..SequenceLoaderConfig::default()
    };
    let l1 = SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap();
    let l4a = SequenceLoader::new(
        ds.clone(),
        SequenceLoaderConfig { rare_class_oversample: 4, ..base_cfg.clone() },
    )
    .unwrap();
    let l4p = SequenceLoader::new(
        ds,
        SequenceLoaderConfig { rare_class_oversample: 4, workers: 4, ..base_cfg.clone() },
    )
    .unwrap();
    let count_wins = |l: &SequenceLoader| {
        let (mut tot, mut ped, mut cyc) = (0usize, 0usize, 0usize);
        for b in l.epoch(0) {
            for win in b.unwrap().frame_boxes.as_ref().unwrap() {
                tot += 1;
                let has = |c: u32| win[1].iter().chain(&win[2]).any(|bx| bx.class_id == c);
                if has(2) {
                    ped += 1;
                } else if has(1) {
                    cyc += 1;
                }
            }
        }
        (tot, ped, cyc)
    };
    let ((t1, p1, c1), (t4, p4, c4)) = (count_wins(&l1), count_wins(&l4a));
    assert!(t1 == 70 && p1 == 4 && p4 == p1 * 4 && c4 == c1 * 2 && t4 > t1);
    let col = |l: &SequenceLoader| l.epoch(2).map(|r| r.unwrap()).collect::<Vec<_>>();
    assert_eq!(col(&l4a), col(&l4p));

    for split in [Split::Val, Split::Test] {
        let sds: Arc<dyn WorldDataset> =
            Arc::new(ImbalancedWorldDs::new(split, 4, 6, vec!["v".into(), "p".into()], false, |e, f| {
                if e == 0 && f == 2 { vec![bx(0), bx(1)] } else { vec![bx(0)] }
            }));
        assert_eq!(
            SequenceLoader::new(sds.clone(), base_cfg.clone()).unwrap().windows_per_epoch(),
            SequenceLoader::new(sds, SequenceLoaderConfig { rare_class_oversample: 8, ..base_cfg.clone() })
                .unwrap()
                .windows_per_epoch()
        );
    }
    let str_ds: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDs::new(Split::Train, 1, 5, vec!["v".into(), "p".into()], false, |_, fi| {
            match fi {
                0 | 2 | 4 => vec![bx(0), bx(1)],
                1 | 3 => vec![bx(0); 10],
                _ => vec![],
            }
        }));
    assert_eq!(
        SequenceLoader::new(
            str_ds,
            SequenceLoaderConfig {
                context_len: 1,
                rollout_len: 2,
                frame_stride: 2,
                rare_class_oversample: 4,
                ..base_cfg.clone()
            }
        )
        .unwrap()
        .windows_per_epoch(),
        1
    );
    let bal_ds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDs::new(
        Split::Train,
        4,
        6,
        vec!["a".into(), "b".into(), "c".into()],
        false,
        |_, _| vec![bx(0), bx(1), bx(2)],
    ));
    assert_eq!(
        SequenceLoader::new(bal_ds.clone(), base_cfg.clone()).unwrap().windows_per_epoch(),
        SequenceLoader::new(bal_ds, SequenceLoaderConfig { rare_class_oversample: 8, ..base_cfg.clone() })
            .unwrap()
            .windows_per_epoch()
    );
    let tr_ds: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDs::new(Split::Train, 2, 5, vec!["v".into(), "p".into()], true, |e, f| {
            if e == 0 && f == 4 { vec![bx(0), bx(1)] } else { vec![bx(0)] }
        }));
    assert_eq!(
        SequenceLoader::new(
            tr_ds,
            SequenceLoaderConfig { terminal_oversample: 3, rare_class_oversample: 5, ..base_cfg }
        )
        .unwrap()
        .windows_per_epoch(),
        12
    );
}

fn rare_class_fixture() -> (Arc<dyn WorldDataset>, folo_omni::OmniModelConfig) {
    // The rare box is both a current and a future target. Repeating those
    // two windows four times takes 10 samples to 16, with a partial last batch.
    let bx = |class_id: u32| mk_box(class_id, 0.5, 0.5, 0.25, 0.25);
    let tds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDs::new(
        Split::Train,
        2,
        6,
        vec!["veh".into(), "ped".into()],
        false,
        |e, f| if e == 0 && f == 2 { vec![bx(0), bx(1)] } else { vec![bx(0)] },
    ));
    let mcfg = tiny_disc_cfg([32, 32], 2, 2, 4)
        .with_class_names(vec!["veh".into(), "ped".into()])
        .with_reward_done(false);
    (tds, mcfg)
}

fn rare_class_config(ros: usize, ep: u32) -> OmniTrainConfig {
    OmniTrainConfig { warmup_epochs: 0.5, use_ema: true, rare_class_oversample: ros, ..joint_cfg(ep, 3, 42) }
}

#[test]
fn rare_class_oversample_batch_count_and_bit_exact_resume() {
    let (tds, mcfg) = rare_class_fixture();
    let tr1 = new_world_tr(mcfg.clone(), 7, tds.clone(), None, rare_class_config(1, 2), None).unwrap();
    let rb = TestDir::new("omni-ros-b");
    let mut tr4a = new_world_tr(mcfg.clone(), 7, tds.clone(), None, rare_class_config(4, 2), None).unwrap();
    assert_eq!((tr1.batches_per_epoch(), tr4a.batches_per_epoch()), (4, 6));
    let sum_a = tr4a.run(None, None).unwrap();
    assert!(sum_a.steps_completed == 12 && sum_a.final_train_loss.is_finite());

    let mut tr4b1 = new_world_tr(mcfg, 7, tds.clone(), None, rare_class_config(4, 2), Some(&rb)).unwrap();
    assert!(run_until_epoch(&mut tr4b1, 1).stopped);
    drop(tr4b1);
    let ckpt = rb.path().join("weights/last.folo");
    assert!(
        OmniTrainer::resume_with_config(&ckpt, rare_class_config(1, 2), tds.clone(), None, None).is_err()
    );
    let mut tr4b2 = OmniTrainer::resume(&ckpt, tds, None, Some(rb.path().to_path_buf())).unwrap();
    let sum_b2 = tr4b2.run(None, None).unwrap();
    assert_eq!(sum_b2.final_train_loss.total.to_bits(), sum_a.final_train_loss.total.to_bits());
    assert_eq!(tensor_bits_map(tr4a.model()), tensor_bits_map(tr4b2.model()));
}

#[test]
fn rare_class_run_steps_matches_epoch_with_accumulation_and_self_forcing() {
    let (tds, mcfg) = rare_class_fixture();
    let ga_cfg = OmniTrainConfig {
        grad_accum_steps: 2,
        self_forcing_prob: 0.5,
        self_forcing_steps: 1,
        warmup_epochs: 0.0,
        self_forcing_ramp_epochs: 0,
        ..rare_class_config(4, 1)
    };
    let mut tr_ep = new_world_tr(mcfg.clone(), 9, tds.clone(), None, ga_cfg.clone(), None).unwrap();
    let mut tr_st = new_world_tr(mcfg, 9, tds, None, ga_cfg, None).unwrap();
    let ep_r = tr_ep.train_epoch(0, None).unwrap().unwrap();
    let mut evs = Vec::new();
    let mut on_s = |s: u64, t: u64, a: bool, _: &folo_omni::OmniLossValues| evs.push((s, t, a));
    let st_o = tr_st.run_steps(3, None, Some(&mut on_s)).unwrap();
    assert_eq!(
        (ep_r.steps_completed, st_o.steps_taken, st_o.steps_skipped, st_o.epochs_completed),
        (3, 3, 0, 1)
    );
    assert_eq!(evs, vec![(1, 1, true), (2, 2, true), (3, 3, true)]);
    assert_eq!(tensor_bits_map(tr_ep.model()), tensor_bits_map(tr_st.model()));
}

#[test]
fn nan_updates_are_skipped_by_run_and_run_steps() {
    let (tds, mcfg) = rare_class_fixture();
    let mk_nan = || {
        let m = new_model(mcfg.clone(), 11);
        corrupt_tensor_nan(&m, |n| n == "encoder.stem_conv.conv.weight");
        m
    };
    let ncfg = joint_cfg(1, 3, 11);
    let nsum = OmniTrainer::new_world(mk_nan(), tds.clone(), None, ncfg.clone(), None)
        .unwrap()
        .run(None, None)
        .unwrap();
    assert!(nsum.steps_completed == 0 && nsum.steps_skipped > 0);
    let mut saw_skip = false;
    let mut ncb = |_: u64, _: u64, a: bool, _: &folo_omni::OmniLossValues| {
        if !a {
            saw_skip = true;
        }
    };
    let nst = OmniTrainer::new_world(mk_nan(), tds, None, ncfg, None)
        .unwrap()
        .run_steps(1, None, Some(&mut ncb))
        .unwrap();
    assert!(nst.steps_taken == 1 && nst.steps_skipped == 1 && nst.steps_completed == 0 && saw_skip);
}

#[test]
fn unboxed_self_supervision_ignores_rare_class_oversampling() {
    let udir = TestDir::new("omni-ros-unbox");
    let uds = make_arena_world_ds(&udir, 2, 5, false, 99);
    let sm = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let mk_ss = |ros: usize| {
        new_world_tr(
            sm.clone(),
            8,
            uds.clone(),
            None,
            OmniTrainConfig {
                mode: OmniTrainMode::WorldSelfSupervised,
                rare_class_oversample: ros,
                ..joint_cfg(1, 4, 8)
            },
            None,
        )
        .unwrap()
        .batches_per_epoch()
    };
    assert_eq!(mk_ss(1), mk_ss(4));
}
