//! GPU vs CPU parity (F32 & F16), backward parity, dispatch trace, and `ForwardPlans::run_many`
//! rollout replay tests for `FoloOmniModel`.

mod common;

use common::{
    assert_bits_eq, assert_close, assert_grads_close, gpu, make_future_pyramid, perturb_zero_inits,
    private_gpu, sq_mean_sum, tiny_cfg,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig};

use folo_omni::{FoloOmniModel, FuturePyramid};

#[test]
fn gpu_omni_vision_and_prior_fusion_parity() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(701);
    let cpu_model =
        FoloOmniModel::new(tiny_cfg(32, 32, 3, 2).with_o2o_head(true), &mut Rng::seed(702)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);
    cpu_model.eval();

    let x_cpu = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let prior_cpu = make_future_pyramid(2, 32, 32, 0.5, &mut rng);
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
        assert_close(&hv_g.box_raw, &hv_cpu.box_raw, atol, rtol, &format!("vision box {dt}"));
        assert_close(&hv_g.cls_raw, &hv_cpu.cls_raw, atol, rtol, &format!("vision cls {dt}"));
        assert_close(
            hv_g.iou_raw.as_ref().unwrap(),
            hv_cpu.iou_raw.as_ref().unwrap(),
            atol,
            rtol,
            &format!("vision iou {dt}"),
        );
        assert_close(&hp_g.box_raw, &hp_cpu.box_raw, atol, rtol, &format!("prior box {dt}"));
        assert_close(&hp_g.cls_raw, &hp_cpu.cls_raw, atol, rtol, &format!("prior cls {dt}"));
    }
}

#[test]
fn gpu_omni_dynamics_memory_future_and_rollout_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(801);
    let cpu_model =
        FoloOmniModel::new(tiny_cfg(32, 32, 3, 2).with_memory_channels(8), &mut Rng::seed(802)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);
    let mut gpu_model = cpu_model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();

    let x_cpu = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).requires_grad_();
    let ctx_cpu = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let (t_cpu, tau_cpu, act_cpu) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap(),
        Tensor::from_slice(&[0.05f32, 0.2], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 4], [2]).unwrap(),
    );
    let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let (ctx_gpu, t_gpu, tau_gpu, act_gpu) = (
        ctx_cpu.to_device(dev).unwrap(),
        t_cpu.to_device(dev).unwrap(),
        tau_cpu.to_device(dev).unwrap(),
        act_cpu.to_device(dev).unwrap(),
    );

    let y_cpu = cpu_model
        .predict_velocity_omni(&x_cpu, &ctx_cpu, &t_cpu, &tau_cpu, &act_cpu, None, None, true)
        .unwrap();
    let y_gpu = gpu_model
        .predict_velocity_omni(&x_gpu, &ctx_gpu, &t_gpu, &tau_gpu, &act_gpu, None, None, true)
        .unwrap();
    let (fp_c, fp_g) = (y_cpu.future_pyramid.as_ref().unwrap(), y_gpu.future_pyramid.as_ref().unwrap());
    for (g, c, lbl) in [
        (&y_gpu.velocity, &y_cpu.velocity, "vel"),
        (y_gpu.reward.as_ref().unwrap(), y_cpu.reward.as_ref().unwrap(), "rew"),
        (y_gpu.done_logits.as_ref().unwrap(), y_cpu.done_logits.as_ref().unwrap(), "done"),
        (y_gpu.memory_out.as_ref().unwrap(), y_cpu.memory_out.as_ref().unwrap(), "mem"),
        (&fp_g.f3, &fp_c.f3, "f3"),
        (&fp_g.f4, &fp_c.f4, "f4"),
        (&fp_g.f5, &fp_c.f5, "f5"),
    ] {
        assert_close(g, c, 3e-3, 3e-3, lbl);
    }

    let loss_of = |y: &folo_omni::OmniVelocityOutput| {
        sq_mean_sum(&[
            &y.velocity,
            y.reward.as_ref().unwrap(),
            y.done_logits.as_ref().unwrap(),
            &y.future_pyramid.as_ref().unwrap().f3,
        ])
    };
    let (g_cpu, g_gpu) = (loss_of(&y_cpu).backward().unwrap(), loss_of(&y_gpu).backward().unwrap());
    assert_close(g_gpu.get(&x_gpu).unwrap(), g_cpu.get(&x_cpu).unwrap(), 6e-3, 6e-3, "gpu dx");
    assert_grads_close(&gpu_model, &g_gpu, &cpu_model, &g_cpu, 8e-3, 8e-3, "gpu");

    if folo_core::backend::computes_f16(dev) {
        let mut f16_model = cpu_model.clone_weights().unwrap();
        f16_model.to_dtype(DType::F16).unwrap();
        f16_model.to_device(dev).unwrap();
        f16_model.eval();
        let _g = no_grad();
        let to16 = |t: &Tensor| t.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        let y_f16 = f16_model
            .predict_velocity_omni(
                &to16(&x_cpu),
                &to16(&ctx_cpu),
                &to16(&t_cpu),
                &to16(&tau_cpu),
                &act_gpu,
                None,
                None,
                true,
            )
            .unwrap();
        assert_eq!(y_f16.velocity.dtype(), DType::F16);
        assert_close(&y_f16.velocity, &y_cpu.velocity, 8e-2, 5e-2, "f16 vel");
        assert_close(&y_f16.future_pyramid.as_ref().unwrap().f3, &fp_c.f3, 8e-2, 5e-2, "f16 f3");
    }

    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let mut cpu_eng = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 321).unwrap();
    let mut gpu_eng = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 321).unwrap();
    cpu_eng.reset_tensor(init_ctx.clone(), Some(321)).unwrap();
    gpu_eng.reset_tensor(init_ctx, Some(321)).unwrap();
    for (i, a) in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)]
        .iter()
        .enumerate()
    {
        assert_close(
            &gpu_eng.step(a).unwrap().frame,
            &cpu_eng.step(a).unwrap().frame,
            6e-3,
            6e-3,
            &format!("rollout {i}"),
        );
    }
    assert!(gpu_eng.plan_replays() >= 1, "expected plan replays >= 1 (refusal={:?})", gpu_eng.plan_refusal());
}

#[test]
fn gpu_omni_up2x_add_cat_dispatch_trace_and_checkpoint_shapes() {
    let Some((dev, ctx)) = private_gpu(32) else { return };
    let mut rng = Rng::seed(910);
    let mut model = FoloOmniModel::new(
        tiny_cfg(32, 32, 3, 2).with_memory_channels(8).with_object_prior(false),
        &mut Rng::seed(911),
    )
    .unwrap();
    perturb_zero_inits(&model, &mut rng);

    let up_weights: Vec<_> =
        model.named_parameters().into_iter().filter(|(n, _)| n.contains(".up.conv.weight")).collect();
    assert!(
        up_weights.len() >= 2
            && up_weights.iter().all(|(_, p)| p.dims().len() == 4 && p.dims()[2..4] == [3, 3])
    );

    model.to_device(dev).unwrap();
    let (x, ctx_t) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[0.05f32, 0.2], [2]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[1u32, 4], [2]).unwrap().to_device(dev).unwrap(),
    );
    {
        let _ng = no_grad();
        let _ = model.predict_velocity_omni(&x, &ctx_t, &t, &tau, &act, None, None, true).unwrap();
    }

    for is_train in [false, true] {
        ctx.trace_begin();
        if is_train {
            let _ = model.predict_velocity_omni(&x, &ctx_t, &t, &tau, &act, None, None, true).unwrap();
        } else {
            let _ng = no_grad();
            let _ = model.predict_velocity_omni(&x, &ctx_t, &t, &tau, &act, None, None, true).unwrap();
        }
        let names: Vec<_> = ctx.trace_end().into_iter().map(|o| o.name).collect();
        assert_eq!(names.iter().filter(|&&n| n == "conv2d_up2x_pack").count(), up_weights.len());
        assert_eq!(names.iter().filter(|&&n| n.starts_with("upsample")).count(), 0);
        if ctx.caps().max_storage_buffers >= 5 {
            assert!(
                names
                    .iter()
                    .filter(|&&n| matches!(n, "gemm_res" | "coop_gemm_res" | "conv_split_finish_res"))
                    .count()
                    >= 9
            );
        }
        if ctx.caps().max_storage_buffers >= folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS {
            assert!(names.iter().filter(|&&n| matches!(n, "gemm_cat" | "coop_gemm_cat")).count() >= 2);
        }
    }
    if ctx.caps().max_storage_buffers >= 5 {
        let _ng = no_grad();
        let _ = model.forward_vision(&x).unwrap();
        ctx.trace_begin();
        let _ = model.forward_vision(&x).unwrap();
        assert!(
            ctx.trace_end()
                .iter()
                .filter(|o| matches!(o.name, "gemm_res" | "coop_gemm_res" | "conv_split_finish_res"))
                .count()
                >= 1
        );
    }
}

#[test]
fn omni_backward_consuming_bit_exact_parity_cpu_and_gpu() {
    let mut rng = Rng::seed(920);
    let cpu_model =
        FoloOmniModel::new(tiny_cfg(32, 32, 3, 2).with_memory_channels(8), &mut Rng::seed(921)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);
    let (x_c, ctx_c) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (t_c, tau_c, act_c) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap(),
        Tensor::from_slice(&[0.05f32, 0.2], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 4], [2]).unwrap(),
    );

    let check = |m: &FoloOmniModel, dev: Device, amp: bool, label: &str| {
        let eval = || {
            let (x, ctx, t, tau, act) = (
                x_c.to_device(dev).unwrap(),
                ctx_c.to_device(dev).unwrap(),
                t_c.to_device(dev).unwrap(),
                tau_c.to_device(dev).unwrap(),
                act_c.to_device(dev).unwrap(),
            );
            folo_core::with_autocast(amp, || {
                let y = m.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, true).unwrap();
                sq_mean_sum(&[
                    &y.velocity,
                    y.reward.as_ref().unwrap(),
                    y.done_logits.as_ref().unwrap(),
                    &y.future_pyramid.as_ref().unwrap().f3,
                ])
            })
        };
        let (g_std, g_con) = (eval().backward().unwrap(), eval().backward_consuming().unwrap());
        for (name, p) in m.named_parameters() {
            match (g_std.get(&p), g_con.get(&p)) {
                (Some(a), Some(b)) => assert_bits_eq(a, b, &format!("{label} {name}")),
                (None, None) => {}
                _ => panic!("{label}: grad presence mismatch on {name}"),
            }
        }
    };
    check(&cpu_model, Device::Cpu, false, "cpu f32");
    if let Some(dev) = gpu() {
        let mut gm = cpu_model.clone_weights().unwrap();
        gm.to_device(dev).unwrap();
        check(&gm, dev, false, "gpu f32");
        if folo_core::backend::computes_f16(dev) {
            check(&gm, dev, true, "gpu amp");
        }
    }
}
