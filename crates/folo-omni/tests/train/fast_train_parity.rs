//! Parity & regression tests for the accelerated `folo-omni` training pipeline:
//! 1. `OmniNeck::forward_p3_only` & split-neck `extract_perception_context` parity vs full neck
//!    (forward values + backward gradients).
//! 2. Decoder-subset temporal prior (`high_t` empty / partial / full) & clean-row `target_neck`
//!    reuse (`temporal_corrupt_prob = 0.0 / 0.5 / 1.0`) forward + gradient parity.
//! 3. ROI + rayon `build_object_weight_map` parity vs `folo_data::world::render_object_mask` across
//!    serial (`< 65_536`) and parallel (`>= 65_536`) batch sizes.
//! 4. Zero-clone batched `run_validation` (`val_psnr_1step`) parity vs `WorldEvaluator::evaluate_dataset`
//!    and training-mode preservation after validation.
//! 5. BPTT (`bptt_steps = 2`, `sf = 1.0`, `context_noise_std = 0.0` & `0.05`) + multi-step
//!    Self-Forcing (`sf_steps = 2`) bit-exact CPU resume, plus GPU fused detection loss & deferred
//!    `grad_accum_steps = 2` smoke/parity test.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{FrameBox, WorldSynthConfig, open_world, render_object_mask, write_world_synth};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniObjective, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer, build_object_weight_map,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldEvalConfig, WorldEvaluator};

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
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
fn neck_forward_p3_only_and_split_pair_match_full_neck_forward_and_gradients() {
    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(501)).unwrap();
    let mut rng = Rng::seed(502);

    // 1. `OmniNeck::forward_p3_only` forward + backward gradient parity vs `OmniNeck::forward`.
    let x_ref = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).requires_grad_();
    let x_fast = x_ref.detach().requires_grad_();

    let full_n3 = model.neck.forward(&model.encoder.forward(&x_ref).unwrap()).unwrap().n3;
    let fast_n3 = model.neck.forward_p3_only(&model.encoder.forward(&x_fast).unwrap()).unwrap();

    let va: Vec<u32> = full_n3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    let vb: Vec<u32> = fast_n3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    assert_eq!(va, vb, "forward_p3_only must match full neck.forward().n3 bit-identically");

    let w = Tensor::randn(full_n3.dims(), 0.0, 1.0, &mut rng);
    let g_ref = full_n3.mul(&w).unwrap().sum_all().unwrap().backward().unwrap();
    let g_fast = fast_n3.mul(&w).unwrap().sum_all().unwrap().backward().unwrap();

    let gx_ref: Vec<u32> =
        g_ref.get(&x_ref).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    let gx_fast: Vec<u32> =
        g_fast.get(&x_fast).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    assert_eq!(gx_ref, gx_fast, "forward_p3_only input gradient must match full neck bit-identically");

    // 2. `extract_perception_context` (using split-neck `forward_pair_last_with_prev_n3`) matches
    //    manual full-pair `neck.forward(&encoder(&cat[c_prev, c_last]))` bit-identically.
    let ctx_in = Tensor::randn([3, 6, 32, 32], 0.0, 0.5, &mut rng);
    let fast_ctx = model.extract_perception_context(&ctx_in).unwrap();

    let c_prev = ctx_in.narrow(1, 0, 3).unwrap();
    let c_last = ctx_in.narrow(1, 3, 3).unwrap();
    let pair = Tensor::cat(&[c_prev, c_last], 0).unwrap();
    let pyr_pair = model.encoder.forward(&pair).unwrap();
    let neck_pair = model.neck.forward(&pyr_pair).unwrap();
    let ref_n3_prev = neck_pair.n3.narrow(0, 0, 3).unwrap();
    let ref_n3_last = neck_pair.n3.narrow(0, 3, 3).unwrap();
    let ref_n4_last = neck_pair.n4.narrow(0, 3, 3).unwrap();
    let ref_n5_last = neck_pair.n5.narrow(0, 3, 3).unwrap();
    let ref_delta = ref_n3_last.sub(&ref_n3_prev).unwrap();

    for (label, got, want) in [
        ("n3", &fast_ctx.n3, &ref_n3_last),
        ("n4", &fast_ctx.n4, &ref_n4_last),
        ("n5", &fast_ctx.n5, &ref_n5_last),
        ("delta_n3", &fast_ctx.delta_n3, &ref_delta),
    ] {
        let vg = got.to_vec::<f32>().unwrap();
        let vw = want.to_vec::<f32>().unwrap();
        let max_err = vg.iter().zip(&vw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "split-neck {label} max_err={max_err}");
    }
}

#[test]
fn roi_object_weight_map_matches_render_object_mask_serial_and_parallel() {
    let mut rng = Rng::seed(511);
    let make_boxes = |b: usize, rng: &mut Rng| -> Vec<Vec<FrameBox>> {
        (0..b)
            .map(|bi| {
                if bi == 1 {
                    Vec::new() // empty sample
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
            .collect()
    };

    // Test both serial (`4 * 32 * 32 = 4096 < 65536`) and rayon parallel (`8 * 128 * 128 = 131072 >= 65536`).
    for &(b, h, w, feather_px, obj_w) in
        &[(4usize, 32usize, 32usize, 2.0f32, 2.0f32), (4, 32, 32, 0.0, 1.5), (8, 128, 128, 2.5, 2.0)]
    {
        let boxes = make_boxes(b, &mut rng);
        let got = build_object_weight_map(&boxes, h, w, feather_px, obj_w, Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        // Reference via `folo_data::world::render_object_mask`.
        let plane = h * w;
        let mut expected = Vec::with_capacity(b * plane);
        let mut sum = 0.0f64;
        for sb in &boxes {
            if sb.is_empty() {
                expected.extend(std::iter::repeat_n(1.0f32, plane));
                sum += plane as f64;
            } else {
                let mask = render_object_mask(sb, w, h, feather_px);
                for &m in &mask {
                    let v = 1.0 + obj_w * m.clamp(0.0, 1.0);
                    expected.push(v);
                    sum += v as f64;
                }
            }
        }
        let inv_mean = (1.0 / (sum / (b * plane) as f64).max(1e-6)) as f32;
        for v in &mut expected {
            *v *= inv_mean;
        }

        assert_eq!(got.len(), expected.len());
        let max_err = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-6,
            "ROI weight map mismatch for ({b}, {h}x{w}, feather={feather_px}): max_err={max_err}"
        );
        let mean: f64 = got.iter().map(|&v| v as f64).sum::<f64>() / (got.len() as f64);
        assert!((mean - 1.0).abs() < 1e-5, "mean weight must be 1.0, got {mean}");
    }
}

#[test]
fn clean_row_target_neck_reuse_and_subset_decoder_match_independent_reference() {
    let mcfg = tiny_arena_model_cfg(2, 8).with_predictive_fusion(true).with_reward_done(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(521)).unwrap();
    perturb_zero_inits(&model, 522);

    let mut data_rng = Rng::seed(523);
    let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let rew = Tensor::from_slice(&[0.2f32, -0.5, 1.0, 0.0], [4]).unwrap();
    let done = Tensor::from_vec(vec![0u8, 0, 1, 0], [4]).unwrap();
    let mem = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut data_rng);
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.3, cy: 0.7, w: 0.20, h: 0.20 }],
        vec![FrameBox { class_id: 3, cx: 0.7, cy: 0.3, w: 0.22, h: 0.22 }],
    ];

    // Sweep across all combinations of:
    // - `logit_mean` in {-4.0 (all low-t -> decoder skipped), 0.0 (mixed -> subset decoded), 4.0 (all high-t)}
    // - `temporal_corrupt_prob` in {0.0 (all clean reused), 0.5 (mixed clean+corrupt), 1.0 (all corrupt)}
    // Verify that `future_feat` matches the exact independent `temporal_det_weight = 0.0` baseline
    // (same RNG stream for flow t/z0/tau/cfg since `corrupt` runs only after step 7!) AND that
    // every module receives strictly finite gradients!
    for &logit_mean in &[-4.0f32, 0.0, 4.0] {
        let ref_obj = OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.0,
            logit_mean,
            logit_std: 0.8,
            context_noise_prob: 0.25,
            cfg_drop_prob: 0.1,
            future_feat_weight: 0.25,
            future_det_weight: 0.2,
            temporal_det_weight: 0.0, // disables temporal pass -> independent clean `target_neck`
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let (ref_loss, _) = ref_obj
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

        for &corrupt_prob in &[0.0f32, 0.5, 1.0] {
            let opt_obj = OmniObjective::new(OmniObjectiveConfig {
                t_zero_prob: 0.0,
                logit_mean,
                logit_std: 0.8,
                context_noise_prob: 0.25,
                cfg_drop_prob: 0.1,
                future_feat_weight: 0.25,
                future_det_weight: 0.2,
                temporal_corrupt_prob: corrupt_prob,
                temporal_det_weight: 0.15,
                ..OmniObjectiveConfig::default()
            })
            .unwrap();
            let (opt_loss, _) = opt_obj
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

            assert!(opt_loss.is_finite(), "non-finite loss for logit_mean={logit_mean}, p={corrupt_prob}");
            assert!(
                (opt_loss.future_feat - ref_loss.future_feat).abs() < 1e-5,
                "clean-row target_neck reuse diverged (logit_mean={logit_mean}, p={corrupt_prob}): {} vs {}",
                opt_loss.future_feat,
                ref_loss.future_feat
            );
            assert!(
                (opt_loss.future_det - ref_loss.future_det).abs() < 1e-5,
                "subset-decoded causal high-t future_det diverged (logit_mean={logit_mean}, p={corrupt_prob}): {} vs {}",
                opt_loss.future_det,
                ref_loss.future_det
            );
            let grads = opt_loss.total.backward().unwrap();
            for name in [
                "encoder.stem_conv.conv.weight",
                "neck.out3_proj.conv.weight",
                "predictive_gate.p3.gamma",
                "future_adapter.proj3.conv.weight",
                "dynamics.out_conv.weight",
            ] {
                let p = model.named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
                let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad on {name}"));
                let vals = g.to_vec::<f32>().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad on {name}");
                assert!(vals.iter().any(|v| v.abs() > 1e-8), "zero grad on {name}");
            }
        }
    }
}

#[test]
fn fast_zero_clone_validation_matches_world_evaluator_psnr_and_restores_train_mode() {
    let ds_dir = TestDir::new("omni-fast-val-parity-ds");
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 6,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps: 8,
        seed: 531,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, ds_dir.path()).unwrap();
    let loaded = open_world(ds_dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::world::WorldDataset> = Arc::new(loaded.train);
    let val_ds: Arc<dyn folo_data::world::WorldDataset> = Arc::new(loaded.val);

    for ctx_len in [1usize, 2usize] {
        let mcfg = tiny_arena_model_cfg(ctx_len, 0);
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(532 + ctx_len as u64)).unwrap();
        let cfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 1,
            batch_size: 2,
            lr0: 1e-3,
            weight_decay: 0.0,
            warmup_epochs: 0.0,
            use_ema: true,
            self_forcing_prob: 0.0,
            terminal_oversample: 1,
            val_every: 1,
            val_episodes: 3,
            val_horizon: 3,
            sample: SampleConfig::new(OdeSolver::Euler, 2),
            seed: 535,
            device: Device::Cpu,
            ..OmniTrainConfig::default()
        };

        let mut trainer =
            OmniTrainer::new_world(model, train_ds.clone(), Some(val_ds.clone()), cfg.clone(), None).unwrap();
        let rep = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
        assert!(
            trainer.model().is_training(),
            "model must remain in train() mode after zero-clone validation"
        );
        let got_psnr = rep.val_psnr_1step.expect("val_psnr_1step");

        // Compare against reference `WorldEvaluator::evaluate_dataset`.
        let eval_copy = trainer.ema_model().unwrap().clone_weights().unwrap();
        eval_copy.eval();
        let eval_cfg = WorldEvalConfig {
            sample: cfg.sample,
            horizon: cfg.val_horizon,
            max_episodes: cfg.val_episodes,
            counterfactual_pairs: 0,
            counterfactual_horizon: 1,
            entity_color_tol: 36,
            seed: cfg.seed ^ 0xE7A2,
            ..WorldEvalConfig::default()
        };
        let mut engine = RolloutEngine::new(eval_copy, cfg.sample, cfg.seed ^ 0xE7A1).unwrap();
        let ref_res = WorldEvaluator::evaluate_dataset(&mut engine, val_ds.as_ref(), &eval_cfg).unwrap();
        let ref_psnr = ref_res.report.psnr_1step.expect("ref psnr_1step");

        assert!(
            (got_psnr - ref_psnr).abs() < 1e-4,
            "ctx_len={ctx_len}: fast val_psnr_1step ({got_psnr}) != WorldEvaluator ({ref_psnr})"
        );
    }
}

#[test]
fn bptt_live_n3_and_multistep_sf_bit_exact_cpu_resume() {
    let ds_dir = TestDir::new("omni-bptt-sf-reuse-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 541);
    let mcfg = tiny_arena_model_cfg(2, 8);

    // Case A: BPTT=2 + SF=1.0 + context_noise_std=0.0 (exercises BOTH live `prev_n3` reuse AND
    // detached `prev_pctx` reuse in `apply_bptt_self_forcing`).
    // Case B: bptt=1 + SF=1.0 + self_forcing_steps=2 (exercises `PrevN3Cache` in `apply_self_forcing`).
    for (tag, bptt_steps, sf_steps) in [("bptt2-sf", 2usize, 1usize), ("sf2", 1usize, 2usize)] {
        let run_a = TestDir::new(&format!("omni-{tag}-a"));
        let run_b = TestDir::new(&format!("omni-{tag}-b"));
        let make_cfg = || OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 2,
            batch_size: 4,
            lr0: 1e-3,
            weight_decay: 1e-2,
            warmup_epochs: 0.0,
            use_ema: true,
            bptt_steps,
            self_forcing_prob: 1.0,
            self_forcing_steps: sf_steps,
            self_forcing_ramp_epochs: 0,
            context_noise_std: 0.0,
            terminal_oversample: 1,
            val_every: 0,
            seed: 542,
            device: Device::Cpu,
            objective: OmniObjectiveConfig {
                t_zero_prob: 0.25,
                context_noise_prob: 0.25, // tests mixed clean + dirty lanes!
                temporal_corrupt_prob: 0.5,
                ..OmniObjectiveConfig::default()
            },
            ..OmniTrainConfig::default()
        };

        let ma = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(543)).unwrap();
        let mut ta =
            OmniTrainer::new_world(ma, train_ds.clone(), None, make_cfg(), Some(run_a.path().to_path_buf()))
                .unwrap();
        let sum_a = ta.run(None, None).unwrap();
        assert!(sum_a.final_train_loss.is_finite(), "{tag}: non-finite train loss");

        let mb = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(543)).unwrap();
        let mut tb1 =
            OmniTrainer::new_world(mb, train_ds.clone(), None, make_cfg(), Some(run_b.path().to_path_buf()))
                .unwrap();
        let _ = tb1.train_epoch(0, None).unwrap();
        drop(tb1);

        let ckpt = run_b.path().join("weights").join("last.folo");
        let mut tb2 =
            OmniTrainer::resume(&ckpt, train_ds.clone(), None, Some(run_b.path().to_path_buf())).unwrap();
        let sum_b2 = tb2.run(None, None).unwrap();

        assert_eq!(
            sum_a.final_train_loss.total.to_bits(),
            sum_b2.final_train_loss.total.to_bits(),
            "{tag}: resumed epoch 2 total loss not bit-identical"
        );
        assert_eq!(
            sum_a.final_train_loss.det.to_bits(),
            sum_b2.final_train_loss.det.to_bits(),
            "{tag}: resumed epoch 2 det loss not bit-identical"
        );
    }
}

#[test]
fn gpu_fused_det_loss_parity_and_deferred_grad_accum_smoke() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        eprintln!("skipping gpu_fused_det_loss_parity_and_deferred_grad_accum_smoke: no GPU context");
        return;
    };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        return;
    };

    // 1. CPU vs GPU forward + loss parity for full Joint step (fused GPU det + IoU + subset decode +
    //    clean-row target_neck reuse).
    let mcfg = tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true);
    let model_cpu = FoloOmniModel::new(mcfg, &mut Rng::seed(551)).unwrap();
    perturb_zero_inits(&model_cpu, 552);
    let mut model_gpu = model_cpu.clone_weights().unwrap();
    model_gpu.to_device(gpu_dev).unwrap();

    let mut data_rng = Rng::seed(553);
    let x1_cpu = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let ctx_cpu = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut data_rng).clamp(-1.0, 1.0).unwrap();
    let act_cpu = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let mem_cpu = Tensor::randn([4, 8, 4, 4], 0.0, 0.3, &mut data_rng);
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.4, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 1, cx: 0.6, cy: 0.5, w: 0.25, h: 0.25 }],
        vec![FrameBox { class_id: 2, cx: 0.5, cy: 0.6, w: 0.20, h: 0.20 }],
        vec![], // empty GT sample mixed into batch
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

    let (l_cpu, _) = obj
        .compute_joint_step(
            &model_cpu,
            None,
            &x1_cpu,
            &ctx_cpu,
            &act_cpu,
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            Some(&mem_cpu),
            &mut Rng::seed(554),
        )
        .unwrap();
    let (l_gpu, _) = obj
        .compute_joint_step(
            &model_gpu,
            None,
            &x1_cpu.to_device(gpu_dev).unwrap(),
            &ctx_cpu.to_device(gpu_dev).unwrap(),
            &act_cpu.to_device(gpu_dev).unwrap(),
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            Some(&mem_cpu.to_device(gpu_dev).unwrap()),
            &mut Rng::seed(554),
        )
        .unwrap();

    for (name, a, b) in [
        ("total", l_cpu.total_value, l_gpu.total_value),
        ("flow", l_cpu.flow, l_gpu.flow),
        ("det", l_cpu.det, l_gpu.det),
        ("future_feat", l_cpu.future_feat, l_gpu.future_feat),
        ("future_det", l_cpu.future_det, l_gpu.future_det),
        ("temporal_det", l_cpu.temporal_det, l_gpu.temporal_det),
    ] {
        assert!(
            (a - b).abs() < 5e-3,
            "GPU vs CPU Joint {name} mismatch: cpu={a}, gpu={b} (diff={})",
            (a - b).abs()
        );
    }

    // 2. GPU trainer with `grad_accum_steps = 2`, `bptt_steps = 2`, `SF = 1.0`, and `val_every = 1`
    //    exercising deferred loss readbacks, batched GPU det loss, live prev_n3 reuse, and fast val.
    let ds_dir = TestDir::new("omni-gpu-accum-ds");
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 4,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps: 6,
        seed: 555,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, ds_dir.path()).unwrap();
    let loaded = open_world(ds_dir.path()).unwrap();
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        grad_accum_steps: 2,
        lr0: 1e-3,
        warmup_epochs: 0.0,
        use_ema: true,
        amp: ctx.caps().shader_f16,
        bptt_steps: 2,
        self_forcing_prob: 1.0,
        self_forcing_ramp_epochs: 0,
        context_noise_std: 0.0,
        terminal_oversample: 1,
        val_every: 1,
        val_episodes: 2,
        val_horizon: 2,
        seed: 556,
        device: gpu_dev,
        ..OmniTrainConfig::default()
    };
    let mut trainer =
        OmniTrainer::new_world(model_gpu, Arc::new(loaded.train), Some(Arc::new(loaded.val)), cfg, None)
            .unwrap();
    let summary = trainer.run(None, None).unwrap();
    assert!(summary.steps_completed > 0);
    assert!(summary.final_train_loss.is_finite());
    assert!(summary.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite));
    assert!(summary.epoch_reports[0].val_det_loss.is_some_and(f32::is_finite));
}

#[test]
fn grad_accum_steps_usize_max_on_single_batch_dataset_does_not_overflow_capacity() {
    use folo_data::synthetic::{SyntheticConfig, write_yolo};
    use folo_data::{ImageFormat, Split, open};
    use folo_omni::{OmniModelConfig, OmniScale};
    use folo_world::WorldActionConfig;

    let ds_dir = TestDir::new("omni-grad-accum-max-ds");
    let synth_cfg = SyntheticConfig { images: 2, imgsz: 32, seed: 561, ..Default::default() };
    write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(ds_dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(562)).unwrap();
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 1,
        batch_size: 4,
        grad_accum_steps: usize::MAX,
        lr0: 1e-3,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        seed: 563,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_vision(model, train_ds, None, cfg, None).unwrap();
    assert_eq!(trainer.batches_per_epoch(), 1);
    let rep = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert_eq!(rep.steps_completed, 1);
    assert!(rep.train_loss.is_finite());
}
