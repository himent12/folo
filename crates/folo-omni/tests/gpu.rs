//! GPU vs CPU parity (F32 & F16), backward parity, and `ForwardPlans::run_many` rollout replay tests
//! for `FoloOmniModel`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig};

use folo_omni::{FoloOmniModel, FuturePyramid, OmniModelConfig, OmniScale};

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

fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

fn perturb_zero_inits(model: &FoloOmniModel, rng: &mut Rng) {
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, rng)).unwrap();
        }
    }
}

#[test]
fn gpu_omni_vision_and_prior_fusion_parity() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(701);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_o2o_head(true);

    let cpu_model = FoloOmniModel::new(cfg, &mut Rng::seed(702)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);
    cpu_model.eval();

    let x_cpu = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let spec = OmniScale::TinyTest.spec();
    let prior_cpu = FuturePyramid {
        f3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.5, &mut rng),
        f4: Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 0.5, &mut rng),
        f5: Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 0.5, &mut rng),
    };

    let _g = no_grad();
    let (hv_cpu, _, _) = cpu_model.forward_vision(&x_cpu).unwrap();
    let (hp_cpu, _, _) = cpu_model.forward_vision_with_prior(&x_cpu, &prior_cpu).unwrap();

    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dtypes {
        let mut gpu_model = cpu_model.clone_weights().unwrap();
        if dt != DType::F32 {
            gpu_model.to_dtype(dt).unwrap();
        }
        gpu_model.to_device(dev).unwrap();
        gpu_model.eval();

        let x_g = x_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let prior_g = FuturePyramid {
            f3: prior_cpu.f3.to_device(dev).unwrap().to_dtype(dt).unwrap(),
            f4: prior_cpu.f4.to_device(dev).unwrap().to_dtype(dt).unwrap(),
            f5: prior_cpu.f5.to_device(dev).unwrap().to_dtype(dt).unwrap(),
        };

        let (hv_g, _, _) = gpu_model.forward_vision(&x_g).unwrap();
        let (hp_g, _, _) = gpu_model.forward_vision_with_prior(&x_g, &prior_g).unwrap();

        let (atol, rtol) = if dt == DType::F16 { (8e-2, 5e-2) } else { (3e-3, 3e-3) };
        assert_close(&hv_g.box_raw, &hv_cpu.box_raw, atol, rtol, &format!("vision box_raw {dt}"));
        assert_close(&hv_g.cls_raw, &hv_cpu.cls_raw, atol, rtol, &format!("vision cls_raw {dt}"));
        assert_close(
            hv_g.iou_raw.as_ref().unwrap(),
            hv_cpu.iou_raw.as_ref().unwrap(),
            atol,
            rtol,
            &format!("vision iou_raw {dt}"),
        );
        assert_close(&hp_g.box_raw, &hp_cpu.box_raw, atol, rtol, &format!("prior box_raw {dt}"));
        assert_close(&hp_g.cls_raw, &hp_cpu.cls_raw, atol, rtol, &format!("prior cls_raw {dt}"));
    }
}

#[test]
fn gpu_omni_dynamics_memory_future_and_rollout_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(801);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);

    let cpu_model = FoloOmniModel::new(cfg, &mut Rng::seed(802)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);

    let mut gpu_model = cpu_model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();

    // 1. Forward & backward parity with object_prior + memory_channels + future_pyramid.
    let x_cpu = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).requires_grad_();
    let ctx_cpu = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t_cpu = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_cpu = Tensor::from_slice(&[0.05f32, 0.2], [2]).unwrap();
    let act_cpu = Tensor::from_slice(&[1u32, 4], [2]).unwrap();

    let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let ctx_gpu = ctx_cpu.to_device(dev).unwrap();
    let t_gpu = t_cpu.to_device(dev).unwrap();
    let tau_gpu = tau_cpu.to_device(dev).unwrap();
    let act_gpu = act_cpu.to_device(dev).unwrap();

    let y_cpu = cpu_model
        .predict_velocity_omni(&x_cpu, &ctx_cpu, &t_cpu, &tau_cpu, &act_cpu, None, None, true)
        .unwrap();
    let y_gpu = gpu_model
        .predict_velocity_omni(&x_gpu, &ctx_gpu, &t_gpu, &tau_gpu, &act_gpu, None, None, true)
        .unwrap();

    assert_close(&y_gpu.velocity, &y_cpu.velocity, 3e-3, 3e-3, "gpu velocity");
    assert_close(y_gpu.reward.as_ref().unwrap(), y_cpu.reward.as_ref().unwrap(), 3e-3, 3e-3, "gpu reward");
    assert_close(
        y_gpu.done_logits.as_ref().unwrap(),
        y_cpu.done_logits.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu done_logits",
    );
    assert_close(
        y_gpu.memory_out.as_ref().unwrap(),
        y_cpu.memory_out.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu memory_out",
    );
    let fp_c = y_cpu.future_pyramid.as_ref().unwrap();
    let fp_g = y_gpu.future_pyramid.as_ref().unwrap();
    assert_close(&fp_g.f3, &fp_c.f3, 3e-3, 3e-3, "gpu future f3");
    assert_close(&fp_g.f4, &fp_c.f4, 3e-3, 3e-3, "gpu future f4");
    assert_close(&fp_g.f5, &fp_c.f5, 3e-3, 3e-3, "gpu future f5");

    let loss_of = |y: &folo_omni::OmniVelocityOutput| {
        let fp = y.future_pyramid.as_ref().unwrap();
        y.velocity
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&y.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&y.done_logits.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&fp.f3.square().unwrap().mean_all().unwrap())
            .unwrap()
    };
    let g_cpu = loss_of(&y_cpu).backward().unwrap();
    let g_gpu = loss_of(&y_gpu).backward().unwrap();
    assert_close(g_gpu.get(&x_gpu).unwrap(), g_cpu.get(&x_cpu).unwrap(), 6e-3, 6e-3, "gpu dx");
    for ((name, pc), (_, pg)) in cpu_model.named_parameters().into_iter().zip(gpu_model.named_parameters()) {
        let (Some(gc), Some(gg)) = (g_cpu.get(&pc), g_gpu.get(&pg)) else { continue };
        assert_close(gg, gc, 8e-3, 8e-3, &format!("gpu grad {name}"));
    }

    // 2. F16 forward parity when hardware supports F16 compute.
    if folo_core::backend::computes_f16(dev) {
        let mut f16_model = cpu_model.clone_weights().unwrap();
        f16_model.to_dtype(DType::F16).unwrap();
        f16_model.to_device(dev).unwrap();
        f16_model.eval();
        let _g = no_grad();
        let y_f16 = f16_model
            .predict_velocity_omni(
                &x_cpu.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap(),
                &ctx_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap(),
                &t_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap(),
                &tau_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap(),
                &act_gpu,
                None,
                None,
                true,
            )
            .unwrap();
        assert_eq!(y_f16.velocity.dtype(), DType::F16);
        assert_close(&y_f16.velocity, &y_cpu.velocity, 8e-2, 5e-2, "f16 velocity");
        assert_close(&y_f16.future_pyramid.as_ref().unwrap().f3, &fp_c.f3, 8e-2, 5e-2, "f16 future f3");
    }

    // 3. RolloutEngine<FoloOmniModel> GPU vs CPU parity AND ForwardPlans::run_many replays >= 1!
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let mut cpu_eng = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 321).unwrap();
    let mut gpu_eng = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 321).unwrap();
    cpu_eng.reset_tensor(init_ctx.clone(), Some(321)).unwrap();
    gpu_eng.reset_tensor(init_ctx, Some(321)).unwrap();

    for (i, a) in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)]
        .iter()
        .enumerate()
    {
        let sc = cpu_eng.step(a).unwrap();
        let sg = gpu_eng.step(a).unwrap();
        assert_close(&sg.frame, &sc.frame, 6e-3, 6e-3, &format!("omni rollout step {i}"));
    }
    assert!(
        gpu_eng.plan_replays() >= 1,
        "expected ForwardPlans::run_many replays >= 1 for RolloutEngine<FoloOmniModel> (replays={}, refusal={:?})",
        gpu_eng.plan_replays(),
        gpu_eng.plan_refusal()
    );
}

#[test]
fn gpu_omni_up2x_add_cat_dispatch_trace_and_checkpoint_shapes() {
    let ctx = match folo_gpu::GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return;
    }
    let dev = Device::Gpu(32);
    folo_gpu::register(ctx.clone(), dev).unwrap();

    let mut rng = Rng::seed(910);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(false);

    let mut model = FoloOmniModel::new(cfg, &mut Rng::seed(911)).unwrap();
    perturb_zero_inits(&model, &mut rng);

    // 1. Verify .folo checkpoint compatibility: every UpStage conv weight stays [C_out, C_in, 3, 3].
    let up_weights: Vec<_> =
        model.named_parameters().into_iter().filter(|(n, _)| n.contains(".up.conv.weight")).collect();
    assert!(up_weights.len() >= 2, "expected UpStage conv weights in OmniDynamicsCore");
    for (name, p) in &up_weights {
        assert_eq!(p.dims().len(), 4, "{name} rank");
        assert_eq!(&p.dims()[2..4], &[3, 3], "{name} must keep 3x3 .folo weight shape");
    }

    model.to_device(dev).unwrap();
    let x = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let ctx_t = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let t = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap().to_device(dev).unwrap();
    let tau = Tensor::from_slice(&[0.05f32, 0.2], [2]).unwrap().to_device(dev).unwrap();
    let act = Tensor::from_slice(&[1u32, 4], [2]).unwrap().to_device(dev).unwrap();

    // Warmup pipelines before tracing.
    {
        let _ng = no_grad();
        let _ = model.predict_velocity_omni(&x, &ctx_t, &t, &tau, &act, None, None, true).unwrap();
    }

    // 2. Trace both no_grad inference and grad-enabled training forward passes.
    for is_train in [false, true] {
        ctx.trace_begin();
        let _out = if is_train {
            model.predict_velocity_omni(&x, &ctx_t, &t, &tau, &act, None, None, true).unwrap()
        } else {
            let _ng = no_grad();
            model.predict_velocity_omni(&x, &ctx_t, &t, &tau, &act, None, None, true).unwrap()
        };
        let ops = ctx.trace_end();
        let names: Vec<_> = ops.iter().map(|o| o.name).collect();
        let up2x_packs = names.iter().filter(|&&n| n == "conv2d_up2x_pack").count();
        let upsamples = names.iter().filter(|&&n| n.starts_with("upsample")).count();
        assert_eq!(
            up2x_packs,
            up_weights.len(),
            "train={is_train}: expected {0} conv2d_up2x_pack dispatches, got {up2x_packs}",
            up_weights.len()
        );
        assert_eq!(upsamples, 0, "train={is_train}: expected 0 upsample dispatches in OmniDynamicsCore");
        if ctx.caps().max_storage_buffers >= 5 {
            let res_convs = names
                .iter()
                .filter(|&&n| n == "gemm_res" || n == "coop_gemm_res" || n == "conv_split_finish_res")
                .count();
            assert!(
                res_convs >= 9,
                "train={is_train}: expected >= 9 fused conv2d_add dispatches in OmniDynamicsCore, got {res_convs}"
            );
        }
        if ctx.caps().max_storage_buffers >= folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS {
            let cat_convs = names.iter().filter(|&&n| n == "gemm_cat" || n == "coop_gemm_cat").count();
            assert!(
                cat_convs >= 2,
                "train={is_train}: expected >= 2 fused 3x3 conv2d_act_cat dispatches in SpatialMemoryCell, got {cat_convs}"
            );
        }
    }

    // 3. Verify vision encoder GnResBlock also dispatches fused conv2d_add.
    if ctx.caps().max_storage_buffers >= 5 {
        let _ng = no_grad();
        let _ = model.forward_vision(&x).unwrap();
        ctx.trace_begin();
        let _ = model.forward_vision(&x).unwrap();
        let ops = ctx.trace_end();
        let res_convs = ops
            .iter()
            .filter(|o| {
                o.name == "gemm_res" || o.name == "coop_gemm_res" || o.name == "conv_split_finish_res"
            })
            .count();
        assert!(res_convs >= 1, "expected GnResBlock fused conv2d_add in forward_vision, got {res_convs}");
    }
}

#[test]
fn omni_backward_consuming_bit_exact_parity_cpu_and_gpu() {
    let mut rng = Rng::seed(920);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);

    let cpu_model = FoloOmniModel::new(cfg, &mut Rng::seed(921)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);

    let x_c = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx_c = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t_c = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_c = Tensor::from_slice(&[0.05f32, 0.2], [2]).unwrap();
    let act_c = Tensor::from_slice(&[1u32, 4], [2]).unwrap();

    let eval_loss = |m: &FoloOmniModel, dev: Device, amp: bool| -> Tensor {
        let x = x_c.to_device(dev).unwrap();
        let ctx = ctx_c.to_device(dev).unwrap();
        let t = t_c.to_device(dev).unwrap();
        let tau = tau_c.to_device(dev).unwrap();
        let act = act_c.to_device(dev).unwrap();
        folo_core::with_autocast(amp, || {
            let y = m.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, true).unwrap();
            let fp = y.future_pyramid.as_ref().unwrap();
            let v = y.velocity.to_dtype(DType::F32)?.square()?.mean_all()?;
            let r = y.reward.as_ref().unwrap().to_dtype(DType::F32)?.square()?.mean_all()?;
            let d = y.done_logits.as_ref().unwrap().to_dtype(DType::F32)?.square()?.mean_all()?;
            let f = fp.f3.to_dtype(DType::F32)?.square()?.mean_all()?;
            v.add(&r)?.add(&d)?.add(&f)
        })
        .unwrap()
    };

    let check_parity = |m: &FoloOmniModel, dev: Device, amp: bool, label: &str| {
        let g_std = eval_loss(m, dev, amp).backward().unwrap();
        let g_con = eval_loss(m, dev, amp).backward_consuming().unwrap();
        for (name, p) in m.named_parameters() {
            match (g_std.get(&p), g_con.get(&p)) {
                (Some(a), Some(b)) => {
                    let av: Vec<u32> = a
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(Device::Cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    let bv: Vec<u32> = b
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(Device::Cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    assert_eq!(av, bv, "{label} grad mismatch on {name}");
                }
                (None, None) => {}
                _ => panic!("{label}: gradient presence mismatch on {name}"),
            }
        }
    };

    check_parity(&cpu_model, Device::Cpu, false, "cpu f32");

    if let Some(dev) = gpu() {
        let mut gpu_model = cpu_model.clone_weights().unwrap();
        gpu_model.to_device(dev).unwrap();
        check_parity(&gpu_model, dev, false, "gpu f32");
        if folo_core::backend::computes_f16(dev) {
            check_parity(&gpu_model, dev, true, "gpu amp");
        }
    }
}
