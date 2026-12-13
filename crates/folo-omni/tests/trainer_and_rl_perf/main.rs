//! Parity, regression, and VRAM-hygiene tests:
//! - Native GPU `F16` `index_select_backward` & `gather_backward`,
//! - `OmniTrainer` `u8` GPU batch upload, `add_owned`, shortcut/Straight-Flow dedup, & VRAM stability,
//! - `OmniRlTrainer` and `OmniPlanner` batched deferred readback parity (`rl_planner_deferred.rs`).

#[path = "../common/mod.rs"]
mod common;
mod rl_planner_deferred;

use std::sync::Arc;

use common::{
    assert_close, assert_grads_close, assert_named_tensors_close, gpu, make_arena_world_ds,
    make_tiny_arena_model, private_gpu, to_cpu_f32,
};
use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling};
use folo_data::{DataLoader, ImageFormat, LoaderConfig, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale, OmniTrainConfig,
    OmniTrainer,
};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

#[test]
fn gpu_f16_index_select_and_gather_backward_parity_duplicates_strided_and_empty() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(4041);
    let q_cpu =
        |t: &Tensor| t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap().detach().requires_grad_();
    let to_gpu_f16 =
        |t: &Tensor| t.to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();

    // 1. index_select forward + backward on F16 with duplicate U32/I64 indices along dims 0..3.
    let x_cpu = Tensor::randn([5, 3, 7], 0.0, 0.75, &mut rng);
    let cases: &[(usize, &[i64], Tensor)] = &[
        (0, &[2, 0, 2, 4, 2, 1], Tensor::randn([6, 3, 7], 0.0, 0.5, &mut rng)),
        (1, &[2, 2, 0, 1, 2], Tensor::randn([5, 5, 7], 0.0, 0.5, &mut rng)),
        (2, &[6, 0, 6, 3, 3, 1, 6, 2, 0], Tensor::randn([5, 3, 9], 0.0, 0.5, &mut rng)),
    ];
    for (dim, idx_i64, w_cpu) in cases {
        let idx_u32: Vec<u32> = idx_i64.iter().map(|&v| v as u32).collect();
        let (x_ref, w_ref) =
            (q_cpu(&x_cpu), w_cpu.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap());
        let y_cpu = x_ref.index_select(*dim, &Tensor::from_slice(idx_i64, [idx_i64.len()]).unwrap()).unwrap();
        let g_cpu =
            y_cpu.mul(&w_ref).unwrap().sum_all().unwrap().backward().unwrap().get(&x_ref).unwrap().clone();
        for use_i64 in [false, true] {
            let x_g = to_gpu_f16(&x_cpu);
            let w_g = w_cpu.to_dtype(DType::F16).unwrap().to_device(dev).unwrap();
            let idx_g = if use_i64 {
                Tensor::from_slice(idx_i64, [idx_i64.len()]).unwrap()
            } else {
                Tensor::from_slice(&idx_u32, [idx_u32.len()]).unwrap()
            }
            .to_device(dev)
            .unwrap();
            let y_g = x_g.index_select(*dim, &idx_g).unwrap();
            assert_eq!(y_g.dtype(), DType::F16);
            assert_close(&y_g, &y_cpu, 1e-3, 1e-3, &format!("f16 idx fwd d={dim}"));
            let g_g = y_g
                .to_dtype(DType::F32)
                .unwrap()
                .mul(&w_g.to_dtype(DType::F32).unwrap())
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap()
                .get(&x_g)
                .unwrap()
                .clone();
            assert_eq!(g_g.dtype(), DType::F16);
            assert_close(&g_g, &g_cpu, 5e-3, 5e-3, &format!("f16 idx bwd d={dim} i64={use_i64}"));
        }
    }

    // 2. Finite-diff directional derivative check on F16 GPU index_select with duplicates.
    let (x_fd, dir) = (Tensor::randn([4, 3], 0.0, 0.5, &mut rng), Tensor::randn([4, 3], 0.0, 0.5, &mut rng));
    let idx_fd = Tensor::from_slice(&[3u32, 1, 3, 0, 1], [5]).unwrap().to_device(dev).unwrap();
    let w_fd = Tensor::randn([5, 3], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let x_leaf = to_gpu_f16(&x_fd);
    let g_fd = x_leaf
        .index_select(0, &idx_fd)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .mul(&w_fd)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&x_leaf)
        .unwrap()
        .clone();
    let analytic: f32 = to_cpu_f32(&g_fd).iter().zip(to_cpu_f32(&dir)).map(|(a, b)| a * b).sum();
    let eps = 1e-2f32;
    let eval_f = |sign: f32| -> f32 {
        let _ng = no_grad();
        let xp = x_fd
            .add(&dir.mul_scalar(sign * eps).unwrap())
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .to_device(dev)
            .unwrap();
        xp.index_select(0, &idx_fd)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .mul(&w_fd)
            .unwrap()
            .sum_all()
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .item::<f32>()
            .unwrap()
    };
    let numeric = (eval_f(1.0) - eval_f(-1.0)) / (2.0 * eps);
    assert!((analytic - numeric).abs() <= 5e-2 + 3e-2 * numeric.abs());

    // 3. Offset/strided index_select_backward + duplicate gather_backward in F16.
    let off_idx = Tensor::from_slice(&[99u32, 2, 0, 2, 1, 77], [6])
        .unwrap()
        .to_device(dev)
        .unwrap()
        .narrow(0, 1, 4)
        .unwrap();
    let x_st = Tensor::randn([3, 5], 0.0, 0.5, &mut rng);
    let w_t = Tensor::randn([5, 4], 0.0, 0.5, &mut rng);
    let (x_st_g, x_st_r) = (to_gpu_f16(&x_st), q_cpu(&x_st));
    let g_st_g = x_st_g
        .index_select(0, &off_idx)
        .unwrap()
        .t()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .mul(&w_t.to_device(dev).unwrap())
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&x_st_g)
        .unwrap()
        .clone();
    let g_st_r = x_st_r
        .index_select(0, &Tensor::from_slice(&[2u32, 0, 2, 1], [4]).unwrap())
        .unwrap()
        .t()
        .unwrap()
        .mul(&w_t)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&x_st_r)
        .unwrap()
        .clone();
    assert_eq!(g_st_g.dtype(), DType::F16);
    assert_close(&g_st_g, &g_st_r, 5e-3, 5e-3, "f16 strided index_select bwd");

    let (gx_cpu, g_idx, gw_cpu) = (
        Tensor::randn([3, 4], 0.0, 0.6, &mut rng),
        Tensor::from_slice(&[0u32, 2, 2, 1, 1, 1, 3, 0, 3], [3, 3]).unwrap(),
        Tensor::randn([3, 3], 0.0, 0.5, &mut rng),
    );
    let (gx_r, gx_g) = (q_cpu(&gx_cpu), to_gpu_f16(&gx_cpu));
    let gg_r = gx_r
        .gather(1, &g_idx)
        .unwrap()
        .mul(&gw_cpu)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&gx_r)
        .unwrap()
        .clone();
    let gg_g = gx_g
        .gather(1, &g_idx.to_device(dev).unwrap())
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .mul(&gw_cpu.to_device(dev).unwrap())
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&gx_g)
        .unwrap()
        .clone();
    assert_eq!(gg_g.dtype(), DType::F16);
    assert_close(&gg_g, &gg_r, 5e-3, 5e-3, "f16 gather bwd");

    // 4. Zero-length slices.
    let empty_idx = Tensor::from_slice(&[] as &[u32], [0]).unwrap().to_device(dev).unwrap();
    for shape in [[4, 5], [0, 4]] {
        let x_e = to_gpu_f16(&Tensor::ones(shape));
        let y_e = x_e.index_select(0, &empty_idx).unwrap();
        assert_eq!((y_e.dims(), y_e.dtype()), ([0, shape[1]].as_slice(), DType::F16));
        let g_e = y_e
            .to_dtype(DType::F32)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap()
            .get(&x_e)
            .unwrap()
            .clone();
        assert_eq!((g_e.dims(), g_e.dtype()), (shape.as_slice(), DType::F16));
        assert!(to_cpu_f32(&g_e).iter().all(|&v| v == 0.0));
    }
}

#[test]
fn omni_trainer_u8_gpu_upload_add_owned_amp_f16_and_shortcut_dedup_parity() {
    let Some(dev) = gpu() else { return };

    // Part A: SequenceBatch u8 GPU upload matches f32 (< 1e-5 loss & param diff).
    let world_dir = TestDir::new("omni-w4-u8-world-parity");
    let world_ds = make_arena_world_ds(&world_dir, 2, 6, true, 4401);
    let make_seq = |u8_frames: bool| {
        SequenceLoader::new(
            world_ds.clone(),
            SequenceLoaderConfig {
                batch_size: 2,
                context_len: 2,
                rollout_len: 1,
                frame_stride: 1,
                size: [32, 32],
                start_padding: StartPadding::RepeatFirst,
                sampling: WindowSampling::AllWindows,
                u8_frames,
                normalize: FrameNormalize::NegOneToOne,
                workers: 0,
                shuffle: true,
                drop_last: false,
                seed: 4402,
                load_boxes: true,
                ..SequenceLoaderConfig::default()
            },
        )
        .unwrap()
        .epoch(0)
        .next()
        .unwrap()
        .unwrap()
    };
    let (batch_f32, batch_u8) = (make_seq(false), make_seq(true));
    assert!(!batch_f32.frames.is_empty() && batch_f32.frames_u8.is_empty());
    assert!(batch_u8.frames.is_empty() && !batch_u8.frames_u8.is_empty());

    let mk_world_trainer = |target_dev: Device, amp: bool, grad_accum: usize, sw: f32, stw: f32| {
        let cfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 2,
            batch_size: 2,
            grad_accum_steps: grad_accum,
            loader_workers: 0,
            lr0: 3e-4,
            warmup_epochs: 0.0,
            use_ema: true,
            amp,
            bptt_steps: 1,
            self_forcing_prob: 0.0,
            terminal_oversample: 1,
            val_every: 0,
            seed: 4404,
            device: target_dev,
            objective: OmniObjectiveConfig {
                shortcut_consistency_weight: sw,
                shortcut_batch_fraction: 0.5,
                flow_straightness_weight: stw,
                straightness_batch_fraction: 0.5,
                ..OmniObjectiveConfig::sota_v2()
            },
            ..OmniTrainConfig::default()
        };
        OmniTrainer::new_world(make_tiny_arena_model(4403, 2), world_ds.clone(), None, cfg, None).unwrap()
    };
    let (mut t_f32, mut t_u8) =
        (mk_world_trainer(dev, false, 1, 0.25, 0.15), mk_world_trainer(dev, false, 1, 0.25, 0.15));
    let (l_f32, l_u8) =
        (t_f32.step_world_batch(&batch_f32).unwrap(), t_u8.step_world_batch(&batch_u8).unwrap());
    assert!(l_f32.is_finite() && l_u8.is_finite());
    assert!(
        (l_f32.total - l_u8.total).abs() < 1e-5
            && (l_f32.flow - l_u8.flow).abs() < 1e-5
            && (l_f32.shortcut - l_u8.shortcut).abs() < 1e-5
            && (l_f32.straightness - l_u8.straightness).abs() < 1e-5
    );
    assert_named_tensors_close(
        &t_f32.model().named_tensors(),
        &t_u8.model().named_tensors(),
        1e-5,
        "u8 vs f32 world",
    );

    // Part B: VisionOnly Batch images_u8 GPU upload matches f32 (< 1e-5).
    let vis_dir = TestDir::new("omni-w4-u8-vision-parity");
    write_yolo(
        &SyntheticConfig { images: 2, imgsz: 32, seed: 4410, ..Default::default() },
        vis_dir.path(),
        ImageFormat::Png,
    )
    .unwrap();
    let loaded_vis = open(vis_dir.path()).unwrap();
    let vis_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded_vis.split(Split::Train).clone());
    let make_vis = |u8_images: bool| {
        DataLoader::new(
            vis_ds.clone(),
            LoaderConfig {
                batch_size: 2,
                imgsz: 32,
                workers: 0,
                shuffle: true,
                seed: 4411,
                augment: None,
                u8_images,
                ..LoaderConfig::default()
            },
        )
        .unwrap()
        .epoch(0)
        .next()
        .unwrap()
        .unwrap()
    };
    let (vb_f32, vb_u8) = (make_vis(false), make_vis(true));
    assert!(
        !vb_f32.images.is_empty()
            && vb_f32.images_u8.is_empty()
            && vb_u8.images.is_empty()
            && !vb_u8.images_u8.is_empty()
    );
    let mk_vis = || {
        let m = FoloOmniModel::new(
            OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                loaded_vis.classes.len(),
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_class_names(loaded_vis.classes.clone()),
            &mut Rng::seed(4412),
        )
        .unwrap();
        let cfg = OmniTrainConfig {
            mode: OmniTrainMode::VisionOnly,
            epochs: 2,
            batch_size: 2,
            loader_workers: 0,
            lr0: 1e-3,
            warmup_epochs: 0.0,
            use_ema: false,
            amp: false,
            val_every: 0,
            seed: 4413,
            device: dev,
            ..OmniTrainConfig::default()
        };
        OmniTrainer::new_vision(m, vis_ds.clone(), None, cfg, None).unwrap()
    };
    let (vl_f32, vl_u8) =
        (mk_vis().step_vision_batch(&vb_f32).unwrap(), mk_vis().step_vision_batch(&vb_u8).unwrap());
    assert!(vl_f32.is_finite() && vl_u8.is_finite() && (vl_f32.det - vl_u8.det).abs() < 1e-5);

    // Part C: GPU self-distill cached_student_ctx vs independent EMA parity + zero EMA grads.
    let mk_ema = |seed| {
        let mut m = make_tiny_arena_model(seed, 2);
        m.to_device(dev).unwrap();
        m.eval();
        for p in m.parameters() {
            p.set_requires_grad(false);
        }
        m
    };
    let mut student = make_tiny_arena_model(4420, 2);
    student.to_device(dev).unwrap();
    let (ema_clone, ema_distinct) = (mk_ema(4420), mk_ema(4421));
    let obj_dedup = OmniObjective::new(OmniObjectiveConfig {
        t_zero_prob: 0.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        det_loss_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        shortcut_consistency_weight: 0.5,
        shortcut_batch_fraction: 0.5,
        flow_straightness_weight: 0.25,
        straightness_batch_fraction: 0.5,
        ..OmniObjectiveConfig::default()
    })
    .unwrap();
    let mut drng = Rng::seed(4422);
    let x1_c =
        Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap().to_device(dev).unwrap();
    let ctx_c =
        Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap().to_device(dev).unwrap();
    let act_c = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap().to_device(dev).unwrap();
    let step = |teacher: Option<&FoloOmniModel>| {
        let (ol, _) = obj_dedup
            .compute_joint_step(
                &student,
                teacher,
                &x1_c,
                &ctx_c,
                &act_c,
                None,
                None,
                None,
                None,
                None,
                &mut Rng::seed(4423),
            )
            .unwrap();
        let g = ol.total.backward().unwrap();
        (ol, g)
    };
    let (ol_self, g_self) = step(None);
    let (ol_clone, g_clone) = step(Some(&ema_clone));
    assert!(ol_self.is_finite() && ol_self.shortcut > 0.0 && ol_self.straightness > 0.0);
    assert!(
        (ol_self.shortcut - ol_clone.shortcut).abs() < 1e-5
            && (ol_self.straightness - ol_clone.straightness).abs() < 1e-5
            && (ol_self.total_value - ol_clone.total_value).abs() < 1e-5
    );
    assert_grads_close(&student, &g_self, &student, &g_clone, 1e-4, 1e-4, "self vs ema");
    let (ol_ema, g_ema) = step(Some(&ema_distinct));
    assert!(ol_ema.is_finite() && ol_ema.shortcut > 0.0 && ol_ema.straightness > 0.0);
    assert!(ema_distinct.named_parameters().iter().all(|(_, tp)| g_ema.get(tp).is_none()));

    // Part D: AMP + grad_accum=2 + sota_v2() + u8_frames + isolated VRAM stability.
    let Some((vram_dev, vram_ctx)) = private_gpu(17) else { return };
    let mut t_amp = mk_world_trainer(vram_dev, vram_ctx.caps().shader_f16, 2, 0.2, 0.15);
    let out1 = t_amp.run_steps(1, None, None).unwrap();
    vram_ctx.sync().unwrap();
    let v1 = vram_ctx.vram_stats();
    let out2 = t_amp.run_steps(1, None, None).unwrap();
    vram_ctx.sync().unwrap();
    let v2 = vram_ctx.vram_stats();
    assert_eq!((out1.steps_taken, out2.steps_taken), (1, 1));
    assert!(out2.final_train_loss.is_finite() && v1.live_bytes > 0 && v2.peak_live_bytes >= v2.live_bytes);
    assert!(v2.live_bytes.saturating_sub(v1.live_bytes) <= 4 * 1024 * 1024);
}
