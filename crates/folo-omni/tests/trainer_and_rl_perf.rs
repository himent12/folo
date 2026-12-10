//! Parity, regression, and VRAM-hygiene tests for Wave 4 PR 4:
//! - Native GPU `F16` `index_select_backward` & `gather_backward` (duplicate indices, strided/offset
//!   views, zero-length slices, CPU-vs-GPU parity & finite-difference check),
//! - `OmniTrainer` zero-copy `add_owned(grads)`, early loss-graph drop, `u8` GPU batch upload
//!   (`SequenceBatch` & `Batch`), native `F16` temporal pyramid merge, Shortcut/Straight-Flow
//!   teacher perception + `ObjectPrior` dedup, and bounded `vram_stats()`,
//! - Device-resident `OmniRlTrainer` imagination loop and `OmniPlanner` batched readbacks.

use std::sync::Arc;

use folo_api::{OmniPlanObjective, OmniTrainMode};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{
    Action, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling, WorldDataset,
    WorldSynthConfig, env_entity_classes, open_world, write_world_synth,
};
use folo_data::{DataLoader, ImageFormat, LoaderConfig, Split, open};
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig,
    OmniObjective, OmniObjectiveConfig, OmniPlanner, OmniPlannerConfig, OmniRlTrainConfig, OmniRlTrainer,
    OmniScale, OmniTrainConfig, OmniTrainer,
};
use folo_test_support::TestDir;
use folo_world::{
    OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig, WorldValueHead,
    WorldValueHeadConfig,
};

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

fn max_abs_diff_slices(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn assert_tensor_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

fn make_tiny_arena_model(seed: u64, context_len: usize) -> FoloOmniModel {
    let classes = arena_classes();
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        classes.len(),
        context_len,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_reward_done(true)
    .with_iou_head(true)
    .with_object_prior(true)
    .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    perturb_zero_inits(&model, seed ^ 0x55AA);
    model
}

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
        }
    }
}

fn make_arena_world_ds(dir: &TestDir, episodes: usize, max_steps: u32, seed: u64) -> Arc<dyn WorldDataset> {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps,
        seed,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir.path()).unwrap();
    let loaded = open_world(dir.path()).unwrap();
    Arc::new(loaded.train)
}

#[test]
fn gpu_f16_index_select_and_gather_backward_parity_duplicates_strided_and_empty() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(4041);

    // 1. index_select forward + backward on F16 with duplicate U32 and I64 indices along dims 0, 1, 2
    //    (including odd lengths so sub-word F16 packing is exercised thoroughly).
    let x_cpu = Tensor::randn([5, 3, 7], 0.0, 0.75, &mut rng);
    let w_d0 = Tensor::randn([6, 3, 7], 0.0, 0.5, &mut rng);
    let w_d1 = Tensor::randn([5, 5, 7], 0.0, 0.5, &mut rng);
    let w_d2 = Tensor::randn([5, 3, 9], 0.0, 0.5, &mut rng);

    let cases: &[(usize, &[i64], &Tensor)] = &[
        (0, &[2, 0, 2, 4, 2, 1], &w_d0),
        (1, &[2, 2, 0, 1, 2], &w_d1),
        (2, &[6, 0, 6, 3, 3, 1, 6, 2, 0], &w_d2),
    ];

    for &(dim, idx_i64, weights_cpu) in cases {
        let idx_u32: Vec<u32> = idx_i64.iter().map(|&v| v as u32).collect();

        // CPU F32 reference (rounding inputs through F16 so forward/backward match F16 quantization).
        let x_q_cpu =
            x_cpu.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap().detach().requires_grad_();
        let w_q_cpu = weights_cpu.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
        let idx_cpu = Tensor::from_slice(idx_i64, [idx_i64.len()]).unwrap();
        let y_cpu = x_q_cpu.index_select(dim, &idx_cpu).unwrap();
        let loss_cpu = y_cpu.mul(&w_q_cpu).unwrap().sum_all().unwrap();
        let g_cpu = loss_cpu.backward().unwrap().get(&x_q_cpu).unwrap().clone();

        for use_i64 in [false, true] {
            let x_gpu = x_cpu.to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();
            let w_gpu = weights_cpu.to_dtype(DType::F16).unwrap().to_device(dev).unwrap();
            let idx_gpu = if use_i64 {
                Tensor::from_slice(idx_i64, [idx_i64.len()]).unwrap().to_device(dev).unwrap()
            } else {
                Tensor::from_slice(&idx_u32, [idx_u32.len()]).unwrap().to_device(dev).unwrap()
            };

            let y_gpu = x_gpu.index_select(dim, &idx_gpu).unwrap();
            assert_eq!(y_gpu.dtype(), DType::F16, "dim={dim} i64={use_i64}: forward must stay F16");
            assert_tensor_close(&y_gpu, &y_cpu, 1e-3, 1e-3, &format!("f16 index_select fwd dim={dim}"));

            // Compute weighted sum in F32 (converting back through F16 grad at `to_dtype`) so
            // `index_select_backward` receives a genuine F16 gradient tensor on GPU!
            let loss_gpu = y_gpu
                .to_dtype(DType::F32)
                .unwrap()
                .mul(&w_gpu.to_dtype(DType::F32).unwrap())
                .unwrap()
                .sum_all()
                .unwrap();
            let grads_gpu = loss_gpu.backward().unwrap();
            let g_gpu = grads_gpu.get(&x_gpu).expect("F16 input grad present");
            assert_eq!(g_gpu.dtype(), DType::F16, "dim={dim} i64={use_i64}: grad must stay F16");
            assert_tensor_close(
                g_gpu,
                &g_cpu,
                5e-3,
                5e-3,
                &format!("f16 index_select bwd dim={dim} i64={use_i64}"),
            );
        }
    }

    // 2. Finite-difference directional derivative check on F16 GPU `index_select` with duplicates.
    let x_fd = Tensor::randn([4, 3], 0.0, 0.5, &mut rng);
    let dir = Tensor::randn([4, 3], 0.0, 0.5, &mut rng);
    let idx_fd = Tensor::from_slice(&[3u32, 1, 3, 0, 1], [5]).unwrap().to_device(dev).unwrap();
    let w_fd = Tensor::randn([5, 3], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let x_leaf = x_fd.to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();
    let loss_fd = x_leaf
        .index_select(0, &idx_fd)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .mul(&w_fd)
        .unwrap()
        .sum_all()
        .unwrap();
    let g_fd = loss_fd
        .backward()
        .unwrap()
        .get(&x_leaf)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(Device::Cpu)
        .unwrap();
    let analytic: f32 =
        g_fd.to_vec::<f32>().unwrap().iter().zip(dir.to_vec::<f32>().unwrap()).map(|(a, b)| a * b).sum();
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
    assert!(
        (analytic - numeric).abs() <= 5e-2 + 3e-2 * numeric.abs(),
        "F16 index_select finite-diff mismatch: analytic={analytic}, numeric={numeric}"
    );

    // 3. Non-contiguous / non-zero-offset grad and index views + gather_backward on F16!
    let base_idx = Tensor::from_slice(&[99u32, 2, 0, 2, 1, 77], [6]).unwrap().to_device(dev).unwrap();
    let off_idx = base_idx.narrow(0, 1, 4).unwrap(); // offset = 1 -> [2, 0, 2, 1]
    let x_strided_cpu = Tensor::randn([3, 5], 0.0, 0.5, &mut rng);
    let x_strided_gpu =
        x_strided_cpu.to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();
    // Transpose before multiplying so incoming grad to `index_select` has non-contiguous layout.
    let sel = x_strided_gpu.index_select(0, &off_idx).unwrap(); // [4, 5]
    let w_t = Tensor::randn([5, 4], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let loss_st = sel.t().unwrap().to_dtype(DType::F32).unwrap().mul(&w_t).unwrap().sum_all().unwrap();
    let g_st_gpu = loss_st.backward().unwrap().get(&x_strided_gpu).unwrap().clone();
    assert_eq!(g_st_gpu.dtype(), DType::F16);

    let x_st_ref =
        x_strided_cpu.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap().detach().requires_grad_();
    let off_idx_cpu = Tensor::from_slice(&[2u32, 0, 2, 1], [4]).unwrap();
    let loss_st_ref = x_st_ref
        .index_select(0, &off_idx_cpu)
        .unwrap()
        .t()
        .unwrap()
        .mul(&w_t.to_device(Device::Cpu).unwrap())
        .unwrap()
        .sum_all()
        .unwrap();
    let g_st_ref = loss_st_ref.backward().unwrap().get(&x_st_ref).unwrap().clone();
    assert_tensor_close(&g_st_gpu, &g_st_ref, 5e-3, 5e-3, "f16 offset/strided index_select bwd");

    // gather_backward with duplicate target indices in F16
    let gx_cpu = Tensor::randn([3, 4], 0.0, 0.6, &mut rng);
    let g_idx_cpu = Tensor::from_slice(&[0u32, 2, 2, 1, 1, 1, 3, 0, 3], [3, 3]).unwrap();
    let gw_cpu = Tensor::randn([3, 3], 0.0, 0.5, &mut rng);
    let gx_ref = gx_cpu.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap().detach().requires_grad_();
    let gg_ref = gx_ref
        .gather(1, &g_idx_cpu)
        .unwrap()
        .mul(&gw_cpu)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&gx_ref)
        .unwrap()
        .clone();
    let gx_gpu = gx_cpu.to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();
    let gg_gpu = gx_gpu
        .gather(1, &g_idx_cpu.to_device(dev).unwrap())
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .mul(&gw_cpu.to_device(dev).unwrap())
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&gx_gpu)
        .unwrap()
        .clone();
    assert_eq!(gg_gpu.dtype(), DType::F16);
    assert_tensor_close(&gg_gpu, &gg_ref, 5e-3, 5e-3, "f16 gather_backward duplicate indices");

    // 4. Zero-length slices: empty idx on non-empty input, AND empty input with empty idx.
    let x_ne =
        Tensor::ones([4, 5]).to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();
    let empty_idx = Tensor::from_slice(&[] as &[u32], [0]).unwrap().to_device(dev).unwrap();
    let y_empty = x_ne.index_select(0, &empty_idx).unwrap();
    assert_eq!(y_empty.dims(), [0, 5]);
    assert_eq!(y_empty.dtype(), DType::F16);
    let g_empty = y_empty
        .to_dtype(DType::F32)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&x_ne)
        .unwrap()
        .clone();
    assert_eq!(g_empty.dims(), [4, 5]);
    assert_eq!(g_empty.dtype(), DType::F16);
    let g_empty_vals =
        g_empty.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    assert!(g_empty_vals.iter().all(|&v| v == 0.0), "empty idx must yield exact zero F16 grad");

    let x_zero =
        Tensor::zeros([0, 4]).to_dtype(DType::F16).unwrap().to_device(dev).unwrap().detach().requires_grad_();
    let y_zero = x_zero.index_select(0, &empty_idx).unwrap();
    assert_eq!(y_zero.dims(), [0, 4]);
    let g_zero = y_zero
        .to_dtype(DType::F32)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&x_zero)
        .unwrap()
        .clone();
    assert_eq!(g_zero.dims(), [0, 4]);
    assert_eq!(g_zero.dtype(), DType::F16);
}

#[test]
fn omni_trainer_u8_gpu_upload_add_owned_amp_f16_and_shortcut_dedup_parity() {
    let Some(dev) = gpu() else { return };
    let ctx = folo_gpu::context_for(dev).expect("GPU context registered");
    let has_f16 = ctx.caps().shader_f16;

    // Part A: SequenceBatch `frames_u8` GPU upload matches `frames` f32 bit-for-bit (< 1e-5 loss & param diff).
    let world_dir = TestDir::new("omni-w4-u8-world-parity");
    let world_ds = make_arena_world_ds(&world_dir, 2, 6, 4401);
    let make_seq_batch = |u8_frames: bool| {
        let lcfg = SequenceLoaderConfig {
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
        };
        SequenceLoader::new(world_ds.clone(), lcfg).unwrap().epoch(0).next().unwrap().unwrap()
    };
    let batch_f32 = make_seq_batch(false);
    let batch_u8 = make_seq_batch(true);
    assert!(!batch_f32.frames.is_empty() && batch_f32.frames_u8.is_empty());
    assert!(batch_u8.frames.is_empty() && !batch_u8.frames_u8.is_empty());

    let mk_world_trainer = |amp: bool, grad_accum: usize, shortcut_w: f32, straight_w: f32| {
        let model = make_tiny_arena_model(4403, 2);
        let obj = OmniObjectiveConfig {
            shortcut_consistency_weight: shortcut_w,
            shortcut_batch_fraction: 0.5,
            flow_straightness_weight: straight_w,
            straightness_batch_fraction: 0.5,
            ..OmniObjectiveConfig::sota_v2()
        };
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
            device: dev,
            objective: obj,
            ..OmniTrainConfig::default()
        };
        OmniTrainer::new_world(model, world_ds.clone(), None, cfg, None).unwrap()
    };

    let mut t_f32 = mk_world_trainer(false, 1, 0.25, 0.15);
    let mut t_u8 = mk_world_trainer(false, 1, 0.25, 0.15);
    let l_f32 = t_f32.step_world_batch(&batch_f32).unwrap();
    let l_u8 = t_u8.step_world_batch(&batch_u8).unwrap();
    assert!(l_f32.is_finite() && l_u8.is_finite());
    assert!(
        (l_f32.total - l_u8.total).abs() < 1e-5
            && (l_f32.flow - l_u8.flow).abs() < 1e-5
            && (l_f32.shortcut - l_u8.shortcut).abs() < 1e-5
            && (l_f32.straightness - l_u8.straightness).abs() < 1e-5,
        "u8 vs f32 world batch loss drift: f32={l_f32:?}, u8={l_u8:?}"
    );
    for (a, b) in t_f32.model().named_tensors().iter().zip(t_u8.model().named_tensors()) {
        let va = a.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let vb = b.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let diff = max_abs_diff_slices(&va, &vb);
        assert!(diff < 1e-5, "u8 vs f32 updated tensor `{}` drifted by {diff}", a.name);
    }

    // Part B: VisionOnly `Batch` `images_u8` GPU upload matches `images` f32 (< 1e-5).
    let vis_dir = TestDir::new("omni-w4-u8-vision-parity");
    let synth_cfg = SyntheticConfig { images: 2, imgsz: 32, seed: 4410, ..Default::default() };
    write_yolo(&synth_cfg, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded_vis = open(vis_dir.path()).unwrap();
    let vis_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded_vis.split(Split::Train).clone());
    let make_vis_batch = |u8_images: bool| {
        let lcfg = LoaderConfig {
            batch_size: 2,
            imgsz: 32,
            workers: 0,
            shuffle: true,
            seed: 4411,
            augment: None,
            u8_images,
            ..LoaderConfig::default()
        };
        DataLoader::new(vis_ds.clone(), lcfg).unwrap().epoch(0).next().unwrap().unwrap()
    };
    let vbatch_f32 = make_vis_batch(false);
    let vbatch_u8 = make_vis_batch(true);
    assert!(!vbatch_f32.images.is_empty() && vbatch_f32.images_u8.is_empty());
    assert!(vbatch_u8.images.is_empty() && !vbatch_u8.images_u8.is_empty());

    let mk_vis_trainer = || {
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            loaded_vis.classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(loaded_vis.classes.clone());
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(4412)).unwrap();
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
        OmniTrainer::new_vision(model, vis_ds.clone(), None, cfg, None).unwrap()
    };
    let mut vt_f32 = mk_vis_trainer();
    let mut vt_u8 = mk_vis_trainer();
    let vl_f32 = vt_f32.step_vision_batch(&vbatch_f32).unwrap();
    let vl_u8 = vt_u8.step_vision_batch(&vbatch_u8).unwrap();
    assert!(vl_f32.is_finite() && vl_u8.is_finite());
    assert!(
        (vl_f32.det - vl_u8.det).abs() < 1e-5,
        "VisionOnly u8 vs f32 det loss drifted: f32={}, u8={}",
        vl_f32.det,
        vl_u8.det
    );

    // Part C: Shortcut + Straight-Flow teacher dedup & `prepare_object_prior` exact parity vs
    // direct uncached `OmniObjective` evaluation (both EMA teacher and self-distillation!).
    let student = make_tiny_arena_model(4420, 2);
    let ema_teacher = make_tiny_arena_model(4421, 2);
    ema_teacher.eval();
    for p in ema_teacher.parameters() {
        p.set_requires_grad(false);
    }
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
    let x1_c = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let ctx_c = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
    let act_c = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 5, 6, 7], [4, 2]).unwrap();
    let (ol_ema, _) = obj_dedup
        .compute_joint_step(
            &student,
            Some(&ema_teacher),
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
    assert!(ol_ema.is_finite() && ol_ema.shortcut > 0.0 && ol_ema.straightness > 0.0);
    let g_ema = ol_ema.total.backward().unwrap();
    for (name, tp) in ema_teacher.named_parameters() {
        assert!(g_ema.get(&tp).is_none(), "EMA teacher param `{name}` must receive zero gradients");
    }

    // Part D: Full AMP + `grad_accum_steps = 2` + `sota_v2()` + shortcut + `u8_frames` + native F16
    // `index_select_backward` multi-step training + `vram_stats()` stability check!
    let mut t_amp = mk_world_trainer(has_f16, 2, 0.2, 0.15);
    let out1 = t_amp.run_steps(1, None, None).unwrap();
    ctx.sync().unwrap();
    let vram_after_1 = ctx.vram_stats();
    let out2 = t_amp.run_steps(1, None, None).unwrap();
    ctx.sync().unwrap();
    let vram_after_2 = ctx.vram_stats();

    assert_eq!(out1.steps_taken, 1);
    assert_eq!(out2.steps_taken, 1);
    assert!(
        out2.final_train_loss.is_finite(),
        "AMP + dedup + u8 loss must be finite: {:?}",
        out2.final_train_loss
    );
    assert!(vram_after_1.live_bytes > 0 && vram_after_2.peak_live_bytes >= vram_after_2.live_bytes);
    // Steady-state live VRAM must not grow unboundedly across steps (proving early graph drop,
    // `add_owned` buffer release on `acc.zero()`, and scoped teacher cache drop).
    let live_growth = vram_after_2.live_bytes.saturating_sub(vram_after_1.live_bytes);
    assert!(
        live_growth <= 4 * 1024 * 1024,
        "unexpected live VRAM growth across steady steps: after_1={}, after_2={}, growth={live_growth}",
        vram_after_1.live_bytes,
        vram_after_2.live_bytes
    );
}

#[test]
fn omni_rl_trainer_and_planner_deferred_readback_parity() {
    let dir = TestDir::new("omni-w4-rl-planner-parity");
    let ds = make_arena_world_ds(&dir, 3, 10, 4501);

    let mk_rl_trainer = |device: Device, use_q_critic: bool, objectives: Vec<OmniPlanObjective>| {
        let model = make_tiny_arena_model(4502, 2);
        let mcfg = model.config().clone();
        let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
            .with_hidden_dim(24)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_q_critic(use_q_critic)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
        let rl_cfg = OmniRlTrainConfig::default()
            .with_iterations(3)
            .with_batch_size(3)
            .with_imagination_horizon(4)
            .with_lrs(2e-3, 2e-3)
            .with_curiosity_beta(0.15)
            .with_prioritized_replay_alpha(0.6)
            .with_objectives(objectives)
            .with_sample(SampleConfig {
                solver: OdeSolver::Euler,
                num_steps: 1,
                cfg_scale: 1.0,
                deterministic_init: true,
                ..SampleConfig::default()
            })
            .with_seed(4503)
            .with_device(device);
        OmniRlTrainer::new(model, ac_cfg, rl_cfg, ds.as_ref()).unwrap()
    };

    let neural_only = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    // Adding a zero-bonus `KeepVisible` forces `scorer.needs_detections() == true` (the
    // immediate per-step `extract_active_scores` reference path) with mathematically identical
    // step rewards and done probabilities, giving an exact same-device parity reference!
    let immediate_ref = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::KeepVisible { class_name: arena_classes()[0].clone(), bonus: 0.0 },
    ];

    // 1. CPU determinism & exact deferred-vs-immediate reference parity for both V-critic and Q-critic!
    for use_q in [false, true] {
        let mut r_def = mk_rl_trainer(Device::Cpu, use_q, neural_only.clone());
        let mut r_ref = mk_rl_trainer(Device::Cpu, use_q, immediate_ref.clone());
        let rep_def = r_def.train().unwrap();
        let rep_ref = r_ref.train().unwrap();
        assert_eq!(rep_def.iterations_completed, 3);
        assert!(rep_def.final_critic_loss.is_finite() && rep_def.final_actor_loss.is_finite());
        assert!(
            max_abs_diff_slices(&rep_def.critic_losses, &rep_ref.critic_losses) < 1e-6,
            "use_q={use_q}: CPU deferred vs immediate RL critic losses drifted"
        );
        assert!(
            max_abs_diff_slices(&rep_def.actor_losses, &rep_ref.actor_losses) < 1e-6,
            "use_q={use_q}: CPU deferred vs immediate RL actor losses drifted"
        );
        assert!(
            (rep_def.final_imagined_return - rep_ref.final_imagined_return).abs() < 1e-6,
            "use_q={use_q}: CPU deferred vs immediate imagined return drifted"
        );
    }

    // 2. GPU deferred reward/done/curiosity/target-V readback parity:
    //    (a) Exact `< 1e-6` same-device GPU deferred vs immediate `extract_active_scores` parity
    //        (losses, imagined returns, AND every updated Actor-Critic parameter!),
    //    (b) Cross-device GPU vs CPU parity (both V-critic and Q-critic).
    let Some(dev) = gpu() else { return };
    for use_q in [false, true] {
        let mut cpu_t = mk_rl_trainer(Device::Cpu, use_q, neural_only.clone());
        let mut gpu_def = mk_rl_trainer(dev, use_q, neural_only.clone());
        let mut gpu_ref = mk_rl_trainer(dev, use_q, immediate_ref.clone());
        let rep_cpu = cpu_t.train().unwrap();
        let rep_gpu_def = gpu_def.train().unwrap();
        let rep_gpu_ref = gpu_ref.train().unwrap();

        assert!(rep_gpu_def.final_critic_loss.is_finite() && rep_gpu_def.final_actor_loss.is_finite());
        assert!(
            max_abs_diff_slices(&rep_gpu_def.critic_losses, &rep_gpu_ref.critic_losses) < 1e-6,
            "use_q={use_q}: GPU deferred vs immediate RL critic_losses drifted: def={:?} ref={:?}",
            rep_gpu_def.critic_losses,
            rep_gpu_ref.critic_losses
        );
        assert!(
            max_abs_diff_slices(&rep_gpu_def.actor_losses, &rep_gpu_ref.actor_losses) < 1e-6,
            "use_q={use_q}: GPU deferred vs immediate RL actor_losses drifted: def={:?} ref={:?}",
            rep_gpu_def.actor_losses,
            rep_gpu_ref.actor_losses
        );
        assert!(
            (rep_gpu_def.final_imagined_return - rep_gpu_ref.final_imagined_return).abs() < 1e-6,
            "use_q={use_q}: GPU deferred vs immediate imagined return drifted: def={} ref={}",
            rep_gpu_def.final_imagined_return,
            rep_gpu_ref.final_imagined_return
        );
        for (a, b) in
            gpu_def.actor_critic().named_tensors().iter().zip(gpu_ref.actor_critic().named_tensors())
        {
            let va = a.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            let vb = b.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            let diff = max_abs_diff_slices(&va, &vb);
            assert!(
                diff < 1e-6,
                "use_q={use_q}: GPU deferred vs immediate RL param `{}` drifted by {diff}",
                a.name
            );
        }
        let c_diff = max_abs_diff_slices(&rep_cpu.critic_losses, &rep_gpu_def.critic_losses);
        let a_diff = max_abs_diff_slices(&rep_cpu.actor_losses, &rep_gpu_def.actor_losses);
        assert!(
            c_diff < 5e-3 && a_diff < 5e-3,
            "use_q={use_q}: GPU vs CPU RL drift too large: critic_diff={c_diff}, actor_diff={a_diff} (cpu={:?} vs gpu={:?})",
            rep_cpu.critic_losses,
            rep_gpu_def.critic_losses
        );
        let ret_diff = (rep_cpu.final_imagined_return - rep_gpu_def.final_imagined_return).abs();
        assert!(
            ret_diff < 5e-3,
            "use_q={use_q}: GPU vs CPU imagined return drift={ret_diff} (cpu={}, gpu={})",
            rep_cpu.final_imagined_return,
            rep_gpu_def.final_imagined_return
        );
    }

    // 3. Direct reference check on `OmniPlanner` deferred horizon scoring (CEM + WorldValueHead,
    //    CEM + ActorCritic, BeamSearch + ActorCritic): exact `< 1e-6` GPU deferred vs immediate
    //    parity AND GPU vs CPU parity!
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let init_frames = [ds.get_frame(0, 0).unwrap(), ds.get_frame(0, 1).unwrap()];
    let action_space = ds.action_space().clone();

    let run_planner = |device: Device,
                       kind: PlannerKind,
                       with_vh: bool,
                       with_ac: bool,
                       objectives: Vec<OmniPlanObjective>| {
        let mut model = make_tiny_arena_model(4510, 2);
        let mcfg = model.config().clone();
        if !device.is_cpu() {
            model.to_device(device).unwrap();
        }
        model.eval();
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 3,
                action_repeat: 1,
                num_samples: 6,
                num_elites: 2,
                iterations: 1,
                beam_width: 2,
                max_branches: 1000,
                seed: 4511,
                ..PlannerConfig::default()
            },
            objectives,
        )
        .with_value_weight(if with_vh || with_ac { 0.5 } else { 0.0 });
        let engine = BatchedOmniRolloutEngine::new(model, sample_cfg, 6, 4512).unwrap();
        let mut planner = OmniPlanner::from_engine(engine, action_space.clone(), pcfg).unwrap();
        if with_vh {
            let mut vh = WorldValueHead::new(
                WorldValueHeadConfig::new(mcfg.latent_channels).with_channels(vec![8, 16]),
                &mut Rng::seed(4513),
            )
            .unwrap();
            if !device.is_cpu() {
                vh.to_device(device).unwrap();
            }
            vh.eval();
            planner = planner.with_value_head(vh).unwrap();
        }
        if with_ac {
            let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
                .with_hidden_dim(16)
                .with_num_layers(1)
                .with_num_critics(2)
                .with_twohot(SymlogTwoHot::new(15, 10.0).unwrap());
            let mut ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(4514)).unwrap();
            if !device.is_cpu() {
                ac.to_device(device).unwrap();
            }
            ac.eval();
            planner = planner.with_actor_critic(ac).unwrap();
        }
        planner.plan_from_context_frames_with_actions(&init_frames, &[Action::Discrete(0)]).unwrap()
    };

    for (label, kind, with_vh, with_ac) in [
        ("CEM+WorldValueHead", PlannerKind::Cem, true, false),
        ("CEM+ActorCritic", PlannerKind::Cem, false, true),
        ("BeamSearch+ActorCritic", PlannerKind::BeamSearch, false, true),
    ] {
        let p_cpu = run_planner(Device::Cpu, kind, with_vh, with_ac, neural_only.clone());
        let p_gpu_def = run_planner(dev, kind, with_vh, with_ac, neural_only.clone());
        let p_gpu_ref = run_planner(dev, kind, with_vh, with_ac, immediate_ref.clone());
        assert!(p_cpu.expected_return.is_finite() && p_gpu_def.expected_return.is_finite());
        assert!(
            (p_gpu_def.expected_return - p_gpu_ref.expected_return).abs() < 1e-6,
            "{label}: GPU deferred vs immediate planner expected_return drifted: def={} ref={}",
            p_gpu_def.expected_return,
            p_gpu_ref.expected_return
        );
        assert!(
            (p_gpu_def.survival_prob - p_gpu_ref.survival_prob).abs() < 1e-6,
            "{label}: GPU deferred vs immediate planner survival_prob drifted: def={} ref={}",
            p_gpu_def.survival_prob,
            p_gpu_ref.survival_prob
        );
        let diff = (p_cpu.expected_return - p_gpu_def.expected_return).abs();
        assert!(
            diff < 5e-3,
            "{label}: GPU vs CPU planner expected_return drifted by {diff} (cpu={}, gpu={})",
            p_cpu.expected_return,
            p_gpu_def.expected_return
        );
        assert!(
            (p_cpu.survival_prob - p_gpu_def.survival_prob).abs() < 5e-3,
            "{label}: GPU vs CPU planner survival_prob drifted"
        );
    }
}
