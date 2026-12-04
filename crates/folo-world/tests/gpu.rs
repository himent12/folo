//! GPU parity, AMP training step, and `ForwardPlans::run_many` multi-step ODE replay tests.

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig,
    WorldTrainer,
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

fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

#[test]
fn gpu_flow_world_model_parity_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2026);
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_reward_done(true);

    let cpu_model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(10)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in cpu_model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.1, &mut rng)).unwrap();
            }
        }
    }
    let mut gpu_model = FlowWorldModel::new(cfg, &mut Rng::seed(999)).unwrap();
    {
        let _g = no_grad();
        for (d, s) in gpu_model.named_tensors().iter().zip(cpu_model.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    gpu_model.to_device(dev).unwrap();

    // 1. Forward & backward parity on GPU vs CPU.
    let x_cpu = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).requires_grad_();
    let ctx_cpu = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t_cpu = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_cpu = Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap();
    let act_cpu = Tensor::from_slice(&[1u32, 4], [2]).unwrap();

    let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let ctx_gpu = ctx_cpu.to_device(dev).unwrap();
    let t_gpu = t_cpu.to_device(dev).unwrap();
    let tau_gpu = tau_cpu.to_device(dev).unwrap();
    let act_gpu = act_cpu.to_device(dev).unwrap();

    let y_cpu = cpu_model.predict_velocity(&x_cpu, &ctx_cpu, &t_cpu, &tau_cpu, &act_cpu).unwrap();
    let y_gpu = gpu_model.predict_velocity(&x_gpu, &ctx_gpu, &t_gpu, &tau_gpu, &act_gpu).unwrap();
    assert_close(&y_gpu.velocity, &y_cpu.velocity, 2e-3, 2e-3, "gpu velocity forward");
    assert_close(y_gpu.reward.as_ref().unwrap(), y_cpu.reward.as_ref().unwrap(), 2e-3, 2e-3, "gpu reward");
    assert_close(
        y_gpu.done_logits.as_ref().unwrap(),
        y_cpu.done_logits.as_ref().unwrap(),
        2e-3,
        2e-3,
        "gpu done_logits",
    );

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let rew_cpu = Tensor::from_slice(&[1.0f32, -0.25], [2]).unwrap();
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
        (l_gpu.total_value - l_cpu.total_value).abs() < 2e-3,
        "loss parity: gpu={}, cpu={}",
        l_gpu.total_value,
        l_cpu.total_value
    );
    let g_cpu = l_cpu.total.backward().unwrap();
    let g_gpu = l_gpu.total.backward().unwrap();
    for ((name, pc), (_, pg)) in cpu_model.named_parameters().into_iter().zip(gpu_model.named_parameters()) {
        assert_close(
            g_gpu.get(&pg).unwrap(),
            g_cpu.get(&pc).unwrap(),
            5e-3,
            5e-3,
            &format!("gpu grad {name}"),
        );
    }

    // 2. RolloutEngine GPU-vs-CPU parity AND ForwardPlans::run_many replays >= 1 on multi-step ODEs.
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let mut cpu_engine =
        RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    let mut gpu_engine =
        RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    cpu_engine.reset_tensor(init_ctx.clone(), Some(555)).unwrap();
    gpu_engine.reset_tensor(init_ctx.clone(), Some(555)).unwrap();

    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)];
    for (i, a) in actions.iter().enumerate() {
        let sc = cpu_engine.step(a).unwrap();
        let sg = gpu_engine.step(a).unwrap();
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, &format!("midpoint step {i}"));
    }
    assert!(
        gpu_engine.plan_replays() >= 1,
        "expected ForwardPlans::run_many replay on 2-step Midpoint (replays={}, refusal={:?})",
        gpu_engine.plan_replays(),
        gpu_engine.plan_refusal()
    );

    // 3. context_len == 1 repeating the exact same discrete action must still hit ForwardPlans replay
    //    (verifies action_history is omitted from plan inputs so there is no duplicate-buffer aliasing).
    let cfg_l1 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut gpu_l1 = FlowWorldModel::new(cfg_l1, &mut Rng::seed(29)).unwrap();
    gpu_l1.to_device(dev).unwrap();
    gpu_l1.eval();
    let mut eng_l1 = RolloutEngine::new(gpu_l1, SampleConfig::new(OdeSolver::Euler, 1), 99).unwrap();
    eng_l1.reset_tensor(Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng), Some(99)).unwrap();
    for _ in 0..4 {
        eng_l1.step(&Action::Discrete(2)).unwrap();
    }
    assert!(
        eng_l1.plan_replays() >= 2,
        "expected ForwardPlans replay when repeating a discrete action at context_len=1 (replays={}, refusal={:?})",
        eng_l1.plan_replays(),
        eng_l1.plan_refusal()
    );

    // Also verify 3-step Euler replays cleanly on the same engine.
    let replays_before = gpu_engine.plan_replays();
    gpu_engine.set_sample_config(SampleConfig::new(OdeSolver::Euler, 3)).unwrap();
    for a in &actions {
        let _ = gpu_engine.step(a).unwrap();
    }
    assert!(
        gpu_engine.plan_replays() > replays_before,
        "expected ForwardPlans::run_many replay on 3-step Euler (before={replays_before}, after={}, refusal={:?})",
        gpu_engine.plan_replays(),
        gpu_engine.plan_refusal()
    );
}

#[test]
fn gpu_amp_training_step() {
    let Some(dev) = gpu() else { return };
    let env_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 12, continuous: Some(false) };
    let mut env = create_env("arena", env_cfg).unwrap();
    let space = env.action_space();
    let mut pol = ScriptedPolicy::new(PolicyKind::default());
    let mut rng = folo_data::Rng::new(19);
    let init = env.reset(19);
    let mut frames = vec![init.frame];
    let mut actions = Vec::new();
    let mut rewards = Vec::new();
    let mut dones = Vec::new();
    let mut info = init.info;
    for _ in 0..8 {
        let a = pol.act("arena", &space, &info, &mut rng);
        let out = env.step(&a);
        actions.push(a.as_discrete().unwrap());
        rewards.push(out.reward);
        dones.push(out.done);
        frames.push(out.frame);
        info = out.info;
    }
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: space,
        fps: 15.0,
        resolution: [32, 32],
        has_rewards: true,
        has_dones: true,
        episodes: vec![InMemoryEpisode {
            id: "ep0".into(),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        }],
    });

    let cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_reward_done(true),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 1,
        batch_size: 4,
        lr0: 1e-3,
        amp: true,
        use_ema: true,
        device: dev,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };

    let mut trainer = WorldTrainer::new(cfg, ds, None).unwrap();
    let sum = trainer.train().unwrap();
    assert_eq!(sum.epochs_completed, 1);
    assert!(sum.final_train_loss.total.is_finite(), "AMP loss non-finite: {:?}", sum.final_train_loss);
    assert!(sum.steps_completed >= 1);
}
