//! Accelerated training pipeline parity tests (split-neck, ROI+rayon weight map, clean-row reuse,
//! subset decoder, zero-clone validation, BPTT/SF resume, GPU fused det & deferred `grad_accum`)
//! and `rare_class_oversample` + `run_steps` / skipped-step tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::Split;
use folo_data::world::{
    FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldDataset, render_object_mask,
};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale, OmniTrainConfig,
    OmniTrainer, build_object_weight_map,
};
use folo_test_support::TestDir;
use folo_world::{
    OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldEvalConfig, WorldEvaluator,
};

use crate::{
    ImbalancedWorldDs, common, corrupt_tensor_nan, find_param, joint_cfg, make_arena_train_val_ds,
    make_arena_world_ds, make_tiny_vision_ds, perturb_zero_inits, tensor_bits_map, tiny_arena_model_cfg,
    vision_cfg,
};

#[test]
fn fast_train_neck_roi_reuse_zero_clone_val_bptt_sf_and_grad_accum_max() {
    // 1. OmniNeck::forward_p3_only & extract_perception_context forward + grad parity vs full neck.
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_reward_done(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(501)).unwrap();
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
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.3, cy: 0.7, w: 0.20, h: 0.20 }],
        vec![FrameBox { class_id: 3, cx: 0.7, cy: 0.3, w: 0.22, h: 0.22 }],
    ];
    for &lm in &[-4.0f32, 0.0, 4.0] {
        let mk = |cp: f32, tw: f32| {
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
        };
        let (rl, _) = mk(0.0, 0.0)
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
            .unwrap();
        for &cp in &[0.0f32, 0.5, 1.0] {
            let (ol, _) = mk(cp, 0.15)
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
                .unwrap();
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
                let v = gs.get(&find_param(&model, n)).unwrap().to_vec::<f32>().unwrap();
                assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1e-8));
            }
        }
    }

    // 4. Zero-clone validation PSNR matches WorldEvaluator and preserves train() mode (ctx_len 1 & 2).
    let vdir = TestDir::new("omni-fast-val-ds");
    let (v_tr, v_va) = make_arena_train_val_ds(&vdir, 6, 8, 531);
    for ctx_len in [1usize, 2] {
        let cfg = OmniTrainConfig {
            use_ema: true,
            val_every: 1,
            val_episodes: 3,
            val_horizon: 3,
            sample: SampleConfig::new(OdeSolver::Euler, 2),
            ..joint_cfg(1, 2, 535)
        };
        let mut tr = OmniTrainer::new_world(
            FoloOmniModel::new(tiny_arena_model_cfg(ctx_len, 0), &mut Rng::seed(532 + ctx_len as u64))
                .unwrap(),
            v_tr.clone(),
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

    // 5. BPTT live prev_n3 & multi-step Self-Forcing bit-exact CPU resume + grad_accum_steps=usize::MAX guard.
    let bdir = TestDir::new("omni-bptt-sf-ds");
    let bds = make_arena_world_ds(&bdir, 2, 5, true, 541);
    for (tag, bptt_steps, sf_steps) in [("bptt2-sf", 2usize, 1usize), ("sf2", 1, 2)] {
        let (ra, rb) = (TestDir::new(&format!("omni-{tag}-a")), TestDir::new(&format!("omni-{tag}-b")));
        let mk = || OmniTrainConfig {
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
            ..joint_cfg(2, 4, 542)
        };
        let sa = OmniTrainer::new_world(
            FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(543)).unwrap(),
            bds.clone(),
            None,
            mk(),
            Some(ra.path().to_path_buf()),
        )
        .unwrap()
        .run(None, None)
        .unwrap();
        let mut tb1 = OmniTrainer::new_world(
            FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(543)).unwrap(),
            bds.clone(),
            None,
            mk(),
            Some(rb.path().to_path_buf()),
        )
        .unwrap();
        tb1.train_epoch(0, None).unwrap();
        drop(tb1);
        let sb2 = OmniTrainer::resume(
            rb.path().join("weights/last.folo"),
            bds.clone(),
            None,
            Some(rb.path().to_path_buf()),
        )
        .unwrap()
        .run(None, None)
        .unwrap();
        assert_eq!(sa.final_train_loss.total.to_bits(), sb2.final_train_loss.total.to_bits());
        assert_eq!(sa.final_train_loss.det.to_bits(), sb2.final_train_loss.det.to_bits());
    }

    let gdir = TestDir::new("omni-ga-max");
    let (gds, _, gmcfg) = make_tiny_vision_ds(&gdir, 2, 32, 561);
    let mut gtr = OmniTrainer::new_vision(
        FoloOmniModel::new(gmcfg, &mut Rng::seed(562)).unwrap(),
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

    let mcfg = tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true);
    let model_cpu = FoloOmniModel::new(mcfg, &mut Rng::seed(551)).unwrap();
    perturb_zero_inits(&model_cpu, 552);
    let mut model_gpu = model_cpu.clone_weights().unwrap();
    model_gpu.to_device(gpu_dev).unwrap();

    let mut rng = Rng::seed(553);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let cx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let mem = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut rng);
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.5, cy: 0.6, w: 0.20, h: 0.20 }],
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
    let (lc, _) = obj
        .compute_joint_step(
            &model_cpu,
            None,
            &x1,
            &cx,
            &act,
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            Some(&mem),
            &mut Rng::seed(554),
        )
        .unwrap();
    let (lg, _) = obj
        .compute_joint_step(
            &model_gpu,
            None,
            &x1.to_device(gpu_dev).unwrap(),
            &cx.to_device(gpu_dev).unwrap(),
            &act.to_device(gpu_dev).unwrap(),
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            Some(&mem.to_device(gpu_dev).unwrap()),
            &mut Rng::seed(554),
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
    let (tr_ds, va_ds) = make_arena_train_val_ds(&ds_dir, 4, 6, 555);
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
fn rare_class_oversample_loader_trainer_resume_run_steps_and_skipped_updates() {
    let mk_box = |class_id: u32| FrameBox { class_id, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 };

    // 1. SequenceLoader rare-class oversampling: minority boost, worker determinism, non-Train guard,
    //    strided gap-frame exclusion, balanced no-op, and max(term, rare) cap.
    let ds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDs::new(
        Split::Train,
        10,
        8,
        vec!["vehicle".into(), "cyclist".into(), "pedestrian".into()],
        false,
        |ep, fi| {
            let mut out = vec![mk_box(0)];
            if (2..7).contains(&ep) && fi < 6 {
                out.push(mk_box(1));
            }
            if (ep == 0 || ep == 1) && fi == 4 {
                out.push(mk_box(2));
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
                if e == 0 && f == 2 { vec![mk_box(0), mk_box(1)] } else { vec![mk_box(0)] }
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
                0 | 2 | 4 => vec![mk_box(0), mk_box(1)],
                1 | 3 => vec![mk_box(0); 10],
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
        |_, _| vec![mk_box(0), mk_box(1), mk_box(2)],
    ));
    assert_eq!(
        SequenceLoader::new(bal_ds.clone(), base_cfg.clone()).unwrap().windows_per_epoch(),
        SequenceLoader::new(bal_ds, SequenceLoaderConfig { rare_class_oversample: 8, ..base_cfg.clone() })
            .unwrap()
            .windows_per_epoch()
    );
    let tr_ds: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDs::new(Split::Train, 2, 5, vec!["v".into(), "p".into()], true, |e, f| {
            if e == 0 && f == 4 { vec![mk_box(0), mk_box(1)] } else { vec![mk_box(0)] }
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

    // 2. OmniTrainer rare_class_oversample: batches_per_epoch, bit-exact resume, mismatch reject,
    //    run_steps + grad_accum_steps=2 + Self-Forcing parity, skipped NaN steps, unboxed WSS no-op.
    let tds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDs::new(
        Split::Train,
        4,
        5,
        vec!["veh".into(), "ped".into()],
        false,
        |e, f| if e == 0 && f == 2 { vec![mk_box(0), mk_box(1)] } else { vec![mk_box(0)] },
    ));
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["veh".into(), "ped".into()])
    .with_reward_done(false);
    let mk_cfg = |ros: usize, ep: u32| OmniTrainConfig {
        warmup_epochs: 0.5,
        use_ema: true,
        rare_class_oversample: ros,
        ..joint_cfg(ep, 4, 42)
    };
    let tr1 = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap(),
        tds.clone(),
        None,
        mk_cfg(1, 2),
        None,
    )
    .unwrap();
    let (ra, rb) = (TestDir::new("omni-ros-a"), TestDir::new("omni-ros-b"));
    let mut tr4a = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap(),
        tds.clone(),
        None,
        mk_cfg(4, 2),
        Some(ra.path().to_path_buf()),
    )
    .unwrap();
    assert_eq!((tr1.batches_per_epoch(), tr4a.batches_per_epoch()), (4, 6));
    let sum_a = tr4a.run(None, None).unwrap();
    assert!(sum_a.steps_completed == 12 && sum_a.final_train_loss.is_finite());

    let mut tr4b1 = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap(),
        tds.clone(),
        None,
        mk_cfg(4, 2),
        Some(rb.path().to_path_buf()),
    )
    .unwrap();
    let stop1 = Arc::new(AtomicBool::new(false));
    let s1c = stop1.clone();
    let mut cb = move |r: &folo_omni::OmniEpochReport| {
        if r.epoch == 1 {
            s1c.store(true, Ordering::Release);
        }
    };
    assert!(tr4b1.run(Some(stop1), Some(&mut cb)).unwrap().stopped);
    drop(tr4b1);
    let ckpt = rb.path().join("weights/last.folo");
    assert!(OmniTrainer::resume_with_config(&ckpt, mk_cfg(1, 2), tds.clone(), None, None).is_err());
    let mut tr4b2 = OmniTrainer::resume(&ckpt, tds.clone(), None, Some(rb.path().to_path_buf())).unwrap();
    let sum_b2 = tr4b2.run(None, None).unwrap();
    assert_eq!(sum_b2.final_train_loss.total.to_bits(), sum_a.final_train_loss.total.to_bits());
    assert_eq!(tensor_bits_map(tr4a.model()), tensor_bits_map(tr4b2.model()));

    let ga_cfg = OmniTrainConfig {
        grad_accum_steps: 2,
        self_forcing_prob: 0.5,
        self_forcing_steps: 1,
        warmup_epochs: 0.0,
        self_forcing_ramp_epochs: 0,
        ..mk_cfg(4, 1)
    };
    let mut tr_ep = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(9)).unwrap(),
        tds.clone(),
        None,
        ga_cfg.clone(),
        None,
    )
    .unwrap();
    let mut tr_st = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(9)).unwrap(),
        tds.clone(),
        None,
        ga_cfg,
        None,
    )
    .unwrap();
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

    // Non-finite skipped steps reported in run() and run_steps().
    let mk_nan = || {
        let m = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(11)).unwrap();
        corrupt_tensor_nan(&m, |n| n == "encoder.stem_conv.conv.weight");
        m
    };
    let ncfg = joint_cfg(1, 4, 11);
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

    // Unboxed WorldSelfSupervised ignores rare_class_oversample > 1 cleanly.
    let udir = TestDir::new("omni-ros-unbox");
    let uds = make_arena_world_ds(&udir, 2, 5, false, 99);
    let sm = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let s1 = OmniTrainer::new_world(
        FoloOmniModel::new(sm.clone(), &mut Rng::seed(8)).unwrap(),
        uds.clone(),
        None,
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            rare_class_oversample: 1,
            ..joint_cfg(1, 4, 8)
        },
        None,
    )
    .unwrap();
    let s4 = OmniTrainer::new_world(
        FoloOmniModel::new(sm, &mut Rng::seed(8)).unwrap(),
        uds,
        None,
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            rare_class_oversample: 4,
            ..joint_cfg(1, 4, 8)
        },
        None,
    )
    .unwrap();
    assert_eq!(s1.batches_per_epoch(), s4.batches_per_epoch());
}
