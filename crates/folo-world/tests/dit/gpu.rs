//! GPU vs CPU parity, `ForwardPlans::run_many` multi-step ODE replay (single, batched, and
//! depth-1 F16), and real F16 AMP `grad_checkpoint` parity tests for [`DiTWorldModel`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel,
};

use crate::{assert_close, clone_dit_model, f32s, perturb_zero_init_layers, synth_image};

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU DiT test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU DiT test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn dit_gpu_parity_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_patch_size(2)
    .with_reward_done(true)
    .with_memory_channels(8);

    let cpu_model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(12)).unwrap();
    perturb_zero_init_layers(&cpu_model, 73, 0.1);

    let mut gpu_model = clone_dit_model(&cpu_model);
    gpu_model.to_device(dev).unwrap();

    // 1. Forward & backward parity on GPU vs CPU (including reward, done, and recurrent memory).
    let x_cpu = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_();
    let ctx_cpu = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let t_cpu = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_cpu = Tensor::from_slice(&[0.0f32, 0.25], [2]).unwrap();
    let act_cpu = Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap();
    let mem_cpu = Tensor::randn([2, 8, 8, 8], 0.0, 0.3, &mut rng);

    let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let ctx_gpu = ctx_cpu.to_device(dev).unwrap();
    let t_gpu = t_cpu.to_device(dev).unwrap();
    let tau_gpu = tau_cpu.to_device(dev).unwrap();
    let act_gpu = act_cpu.to_device(dev).unwrap();
    let mem_gpu = mem_cpu.to_device(dev).unwrap();

    let y_cpu = cpu_model
        .predict_velocity_with_memory(&x_cpu, &ctx_cpu, &t_cpu, &tau_cpu, &act_cpu, Some(&mem_cpu))
        .unwrap();
    let y_gpu = gpu_model
        .predict_velocity_with_memory(&x_gpu, &ctx_gpu, &t_gpu, &tau_gpu, &act_gpu, Some(&mem_gpu))
        .unwrap();
    assert_close(&y_gpu.velocity, &y_cpu.velocity, 3e-3, 3e-3, "gpu dit velocity");
    assert_close(
        y_gpu.reward.as_ref().unwrap(),
        y_cpu.reward.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit reward",
    );
    assert_close(
        y_gpu.done_logits.as_ref().unwrap(),
        y_cpu.done_logits.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit done_logits",
    );
    assert_close(
        y_gpu.memory_out.as_ref().unwrap(),
        y_cpu.memory_out.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit memory_out",
    );

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let rew_cpu = Tensor::from_slice(&[1.0f32, -0.5], [2]).unwrap();
    let done_cpu = Tensor::from_slice(&[0u8, 1], [2]).unwrap();
    let rew_gpu = rew_cpu.to_device(dev).unwrap();
    let done_gpu = done_cpu.to_device(dev).unwrap();

    let l_cpu = obj
        .compute_loss(
            &cpu_model,
            &x_cpu.detach(),
            &ctx_cpu,
            &act_cpu,
            Some(&rew_cpu),
            Some(&done_cpu),
            &mut Rng::seed(33),
        )
        .unwrap();
    let l_gpu = obj
        .compute_loss(
            &gpu_model,
            &x_gpu.detach(),
            &ctx_gpu,
            &act_gpu,
            Some(&rew_gpu),
            Some(&done_gpu),
            &mut Rng::seed(33),
        )
        .unwrap();
    assert!(
        (l_gpu.total_value - l_cpu.total_value).abs() < 3e-3,
        "gpu dit loss parity: gpu={}, cpu={}",
        l_gpu.total_value,
        l_cpu.total_value
    );
    let g_cpu = l_cpu.total.backward().unwrap();
    let g_gpu = l_gpu.total.backward().unwrap();
    for ((name, pc), (_, pg)) in cpu_model.named_parameters().into_iter().zip(gpu_model.named_parameters()) {
        assert_close(
            g_gpu.get(&pg).unwrap(),
            g_cpu.get(&pc).unwrap(),
            8e-3,
            8e-3,
            &format!("gpu dit grad {name}"),
        );
    }

    // 2. RolloutEngine GPU-vs-CPU parity AND ForwardPlans::run_many replays >= 1.
    let init_ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
    let mut cpu_eng = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    let mut gpu_eng = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    cpu_eng.reset_tensor(init_ctx.clone(), Some(555)).unwrap();
    gpu_eng.reset_tensor(init_ctx, Some(555)).unwrap();

    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)];
    for (i, a) in actions.iter().enumerate() {
        let sc = cpu_eng.step(a).unwrap();
        let sg = gpu_eng.step(a).unwrap();
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, &format!("gpu dit midpoint step {i}"));
    }
    assert!(
        gpu_eng.plan_replays() >= 1,
        "expected ForwardPlans::run_many replay on DiT RolloutEngine (replays={}, refusal={:?})",
        gpu_eng.plan_replays(),
        gpu_eng.plan_refusal()
    );

    // 3. BatchedRolloutEngine ForwardPlans::run_many replay on GPU.
    let mut gpu_batched_model = DiTWorldModel::new(cfg, &mut Rng::seed(12)).unwrap();
    perturb_zero_init_layers(&gpu_batched_model, 73, 0.1);
    gpu_batched_model.to_device(dev).unwrap();
    let mut batched_eng =
        BatchedRolloutEngine::new(gpu_batched_model, SampleConfig::new(OdeSolver::Euler, 2), 2, 77).unwrap();
    let frames = vec![synth_image(16, 16, 5), synth_image(16, 16, 6)];
    batched_eng.reset_broadcast(&frames, &[Action::Discrete(0)], Some(77)).unwrap();
    for _ in 0..3 {
        let _ = batched_eng.step_batch(&[Action::Discrete(1), Action::Discrete(4)]).unwrap();
    }
    assert!(
        batched_eng.plan_replays() >= 1,
        "expected ForwardPlans::run_many replay on DiT BatchedRolloutEngine (replays={}, refusal={:?})",
        batched_eng.plan_replays(),
        batched_eng.plan_refusal()
    );

    // 4. Depth-1 recurrent F16 rollout replay + GPU AMP checkpoint backward (gated on `shader_f16`).
    let has_f16 = folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16);
    if has_f16 {
        let cfg_d1 = DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_patch_size(2)
        .with_dims(64, 1, 4)
        .with_memory_channels(8)
        .with_reward_done(true);
        let mut gpu_f16 = DiTWorldModel::new(cfg_d1.clone(), &mut Rng::seed(81)).unwrap();
        perturb_zero_init_layers(&gpu_f16, 82, 0.08);
        gpu_f16.to_dtype(DType::F16).unwrap();
        gpu_f16.to_device(dev).unwrap();
        let mut eng_f16 = RolloutEngine::new(gpu_f16, SampleConfig::new(OdeSolver::Euler, 2), 83).unwrap();
        eng_f16.reset_frames(&[synth_image(16, 16, 1), synth_image(16, 16, 2)], Some(83)).unwrap();
        for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)] {
            let step = eng_f16.step(&a).unwrap();
            assert!(f32s(&step.frame).iter().all(|v| v.is_finite()));
        }
        assert!(
            eng_f16.plan_replays() >= 1,
            "expected ForwardPlans::run_many replay on depth-1 F16 DiT (replays={}, refusal={:?})",
            eng_f16.plan_replays(),
            eng_f16.plan_refusal()
        );

        // Real F16 AMP (`with_autocast(true)`) + `grad_checkpoint` parity on GPU.
        let mut gpu_amp = DiTWorldModel::new(cfg_d1, &mut Rng::seed(84)).unwrap();
        perturb_zero_init_layers(&gpu_amp, 85, 0.08);
        gpu_amp.to_device(dev).unwrap();
        let x_amp = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
        let c_amp = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
        let a_amp = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap().to_device(dev).unwrap();
        let r_amp = Tensor::from_slice(&[0.5f32, -0.5], [2]).unwrap().to_device(dev).unwrap();
        let d_amp = Tensor::from_slice(&[0u8, 1], [2]).unwrap().to_device(dev).unwrap();
        let (l_plain, g_plain) = with_autocast(true, || {
            let probe = gpu_amp.predict_velocity(&x_amp, &c_amp, &t_gpu, &tau_gpu, &a_amp).unwrap();
            assert_eq!(probe.velocity.dtype(), DType::F16, "expected AMP F16 forward velocity on GPU");
            let l = obj
                .compute_loss(
                    &gpu_amp,
                    &x_amp,
                    &c_amp,
                    &a_amp,
                    Some(&r_amp),
                    Some(&d_amp),
                    &mut Rng::seed(86),
                )
                .unwrap();
            let g = l.total.backward().unwrap();
            (l.total_value, g)
        });
        gpu_amp.set_grad_checkpoint(true);
        let (l_ckpt, g_ckpt) = with_autocast(true, || {
            let l = obj
                .compute_loss(
                    &gpu_amp,
                    &x_amp,
                    &c_amp,
                    &a_amp,
                    Some(&r_amp),
                    Some(&d_amp),
                    &mut Rng::seed(86),
                )
                .unwrap();
            let g = l.total.backward().unwrap();
            (l.total_value, g)
        });
        assert!((l_ckpt - l_plain).abs() < 1e-3, "GPU AMP ckpt loss mismatch: {l_ckpt} vs {l_plain}");
        for (name, p) in gpu_amp.named_parameters() {
            assert_close(
                g_ckpt.get(&p).unwrap(),
                g_plain.get(&p).unwrap(),
                5e-3,
                5e-3,
                &format!("gpu amp ckpt grad {name}"),
            );
        }
    }
}
