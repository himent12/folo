//! Rollout engine state-branching, GPU `ForwardPlans::run_many` parity (`context_len = 1` and `> 1`),
//! activation-checkpointing BPTT parity, AMP BPTT, and strict `(memory_shape, memory_out)` contracts.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig, VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale,
    WorldTrainConfig, WorldTrainer, WorldVae, WorldVaeConfig,
};

use super::{assert_close, bits, build_delayed_cue_dataset, gpu};

#[test]
fn rollout_memory_fork_restore_validation_and_gpu_plans_parity() {
    let mut rng = Rng::seed(314);
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_memory_channels(16)
    .with_reward_done(true);

    let cpu_model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(21)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in cpu_model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") || name.contains("fuse_out") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }

    // 1. CPU RolloutEngine state initialization, O(1) fork/restore determinism, and validation.
    let mut cpu_engine = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Euler, 2), 777).unwrap();
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    cpu_engine.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
    let init_mem = cpu_engine.state().memory.as_ref().expect("memory initialized");
    assert_eq!(init_mem.dims(), [1, 16, 4, 4]);
    assert!(init_mem.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    let s1 = cpu_engine.step(&Action::Discrete(1)).unwrap();
    let mem_after_1 = cpu_engine.state().memory.as_ref().unwrap().clone();
    assert!(
        mem_after_1.to_vec::<f32>().unwrap().iter().any(|&v| v.abs() > 1e-5),
        "memory state must become non-zero after step 1"
    );

    let snap = cpu_engine.fork_state();
    let s2a = cpu_engine.step(&Action::Discrete(2)).unwrap();
    let s3a = cpu_engine.step(&Action::Discrete(3)).unwrap();
    let mem_after_3a = cpu_engine.state().memory.as_ref().unwrap().clone();

    cpu_engine.restore_state(snap).unwrap();
    let s2b = cpu_engine.step(&Action::Discrete(2)).unwrap();
    let s3b = cpu_engine.step(&Action::Discrete(3)).unwrap();
    let mem_after_3b = cpu_engine.state().memory.as_ref().unwrap().clone();
    assert_eq!(bits(&s2a.frame), bits(&s2b.frame));
    assert_eq!(bits(&s3a.frame), bits(&s3b.frame));
    assert_eq!(bits(&mem_after_3a), bits(&mem_after_3b));

    // Resetting clears memory back to zeros.
    cpu_engine.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
    assert!(cpu_engine.state().memory.as_ref().unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
    let s1_again = cpu_engine.step(&Action::Discrete(1)).unwrap();
    assert_eq!(bits(&s1.frame), bits(&s1_again.frame));

    // restore_state validation errors.
    let mut bad_none = cpu_engine.fork_state();
    bad_none.memory = None;
    assert!(cpu_engine.restore_state(bad_none).is_err());

    let mut bad_shape = cpu_engine.fork_state();
    bad_shape.memory = Some(Tensor::zeros([1, 8, 4, 4]));
    assert!(cpu_engine.restore_state(bad_shape).is_err());

    let mut bad_dtype = cpu_engine.fork_state();
    bad_dtype.memory = Some(Tensor::zeros_with([1, 16, 4, 4], DType::F16, Device::Cpu).unwrap());
    assert!(cpu_engine.restore_state(bad_dtype).is_err());

    // Stateless engine must reject RolloutState carrying Some(memory).
    let stateless_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    );
    let stateless_model = FlowWorldModel::new(stateless_cfg, &mut Rng::seed(22)).unwrap();
    let mut stateless_eng =
        RolloutEngine::new(stateless_model, SampleConfig::new(OdeSolver::Euler, 1), 1).unwrap();
    assert!(stateless_eng.state().memory.is_none());
    let mut unexpected_mem = stateless_eng.fork_state();
    unexpected_mem.memory = Some(Tensor::zeros([1, 16, 4, 4]));
    assert!(stateless_eng.restore_state(unexpected_mem).is_err());

    // 2. GPU parity (2-step BPTT forward/backward + RolloutEngine ForwardPlans::run_many replays >= 2).
    let Some(dev) = gpu() else { return };
    let mut gpu_model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(999)).unwrap();
    {
        let _g = no_grad();
        for (d, s) in gpu_model.named_tensors().iter().zip(cpu_engine.model().named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    gpu_model.to_device(dev).unwrap();

    // 2-step BPTT forward + backward parity (CPU vs GPU).
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..FlowObjectiveConfig::default()
    })
    .unwrap();
    let x1_0 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let x1_1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx_0 = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let ctx_1 = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let act_0 = Tensor::from_slice(&[1u32, 2, 3, 4], [2, 2]).unwrap();
    let act_1 = Tensor::from_slice(&[2u32, 3, 4, 0], [2, 2]).unwrap();

    let mut r_cpu = Rng::seed(404);
    let (l0_c, h0_c) = obj
        .compute_loss_with_memory(cpu_engine.model(), &x1_0, &ctx_0, &act_0, None, None, None, &mut r_cpu)
        .unwrap();
    let (l1_c, h1_c) = obj
        .compute_loss_with_memory(
            cpu_engine.model(),
            &x1_1,
            &ctx_1,
            &act_1,
            None,
            None,
            h0_c.as_ref(),
            &mut r_cpu,
        )
        .unwrap();
    let g_cpu = l0_c.total.add(&l1_c.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap();

    let mut r_gpu = Rng::seed(404);
    let (l0_g, h0_g) = obj
        .compute_loss_with_memory(
            &gpu_model,
            &x1_0.to_device(dev).unwrap(),
            &ctx_0.to_device(dev).unwrap(),
            &act_0.to_device(dev).unwrap(),
            None,
            None,
            None,
            &mut r_gpu,
        )
        .unwrap();
    let (l1_g, h1_g) = obj
        .compute_loss_with_memory(
            &gpu_model,
            &x1_1.to_device(dev).unwrap(),
            &ctx_1.to_device(dev).unwrap(),
            &act_1.to_device(dev).unwrap(),
            None,
            None,
            h0_g.as_ref(),
            &mut r_gpu,
        )
        .unwrap();
    assert_close(h1_g.as_ref().unwrap(), h1_c.as_ref().unwrap(), 3e-3, 3e-3, "gpu bptt h1 parity");
    let g_gpu = l0_g.total.add(&l1_g.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap();
    for ((name, pc), (_, pg)) in
        cpu_engine.model().named_parameters().into_iter().zip(gpu_model.named_parameters())
    {
        if name.starts_with("mid.memory.") {
            assert_close(
                g_gpu.get(&pg).unwrap(),
                g_cpu.get(&pc).unwrap(),
                8e-3,
                8e-3,
                &format!("gpu bptt grad {name}"),
            );
        }
    }

    // GPU RolloutEngine parity + ForwardPlans::run_many replays >= 2!
    let mut gpu_engine = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Euler, 2), 777).unwrap();
    cpu_engine.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
    gpu_engine.reset_tensor(init_ctx, Some(777)).unwrap();

    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(4)];
    for (i, a) in actions.iter().enumerate() {
        let sc = cpu_engine.step(a).unwrap();
        let sg = gpu_engine.step(a).unwrap();
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, &format!("gpu memory rollout step {i}"));
        assert_close(
            gpu_engine.state().memory.as_ref().unwrap(),
            cpu_engine.state().memory.as_ref().unwrap(),
            5e-3,
            5e-3,
            &format!("gpu memory state step {i}"),
        );
    }
    assert!(
        gpu_engine.plan_replays() >= 2,
        "expected ForwardPlans::run_many >= 2 replays with memory_channels=16 (replays={}, refusal={:?})",
        gpu_engine.plan_replays(),
        gpu_engine.plan_refusal()
    );

    // 3. `context_len == 1` + `memory_channels > 0` repeated-action GPU ForwardPlans replay + fork/restore.
    let cfg_c1 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8);
    let mut m_c1 = FlowWorldModel::new(cfg_c1, &mut Rng::seed(55)).unwrap();
    m_c1.to_device(dev).unwrap();
    let mut eng_c1 = RolloutEngine::new(m_c1, SampleConfig::new(OdeSolver::Euler, 1), 888).unwrap();
    eng_c1.reset_tensor(Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng), Some(888)).unwrap();
    let _ = eng_c1.step(&Action::Discrete(1)).unwrap();
    let snap_c1 = eng_c1.fork_state();
    let r1 = eng_c1.step(&Action::Discrete(1)).unwrap();
    let r2 = eng_c1.step(&Action::Discrete(1)).unwrap();
    let r3 = eng_c1.step(&Action::Discrete(1)).unwrap();
    let mem_c1_a = eng_c1.state().memory.as_ref().unwrap().clone();
    assert!(
        eng_c1.plan_replays() >= 2,
        "context_len=1 + memory_channels>0 must replay ForwardPlans (replays={}, refusal={:?})",
        eng_c1.plan_replays(),
        eng_c1.plan_refusal()
    );
    eng_c1.restore_state(snap_c1).unwrap();
    let r1b = eng_c1.step(&Action::Discrete(1)).unwrap();
    let r2b = eng_c1.step(&Action::Discrete(1)).unwrap();
    let r3b = eng_c1.step(&Action::Discrete(1)).unwrap();
    assert_eq!(bits(&r1.frame), bits(&r1b.frame));
    assert_eq!(bits(&r2.frame), bits(&r2b.frame));
    assert_eq!(bits(&r3.frame), bits(&r3b.frame));
    assert_eq!(bits(&mem_c1_a), bits(eng_c1.state().memory.as_ref().unwrap()));
}

#[test]
fn grad_checkpoint_amp_and_strict_memory_contracts() {
    let mut rng = Rng::seed(2025);
    let base_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8);

    // 1. `grad_checkpoint = true` vs `false` parity across a 2-step BPTT unroll.
    let m_plain = FlowWorldModel::new(base_cfg.clone(), &mut Rng::seed(61)).unwrap();
    let mut ckpt_cfg = base_cfg.clone();
    ckpt_cfg.grad_checkpoint = true;
    let m_ckpt = FlowWorldModel::new(ckpt_cfg, &mut Rng::seed(61)).unwrap();
    {
        let _g = no_grad();
        for (p1, p2) in m_plain.named_tensors().iter().zip(m_ckpt.named_tensors()) {
            if p1.name.starts_with("out_conv.") || p1.name.contains("fuse_out") {
                let w = Tensor::randn(p1.tensor.dims(), 0.0, 0.25, &mut rng);
                p1.tensor.copy_from(&w).unwrap();
                p2.tensor.copy_from(&w).unwrap();
            }
        }
    }
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..FlowObjectiveConfig::default()
    })
    .unwrap();
    let x0 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let c0 = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let c1 = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let a0 = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();
    let a1 = Tensor::from_slice(&[1u32, 2, 3, 0], [2, 2]).unwrap();

    let run_2step = |m: &FlowWorldModel| {
        let mut r = Rng::seed(99);
        let (l0, h0) = obj.compute_loss_with_memory(m, &x0, &c0, &a0, None, None, None, &mut r).unwrap();
        let (l1, h1) =
            obj.compute_loss_with_memory(m, &x1, &c1, &a1, None, None, h0.as_ref(), &mut r).unwrap();
        let grads = l0.total.add(&l1.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap();
        (h1.unwrap(), grads)
    };
    let (h1_p, g_p) = run_2step(&m_plain);
    let (h1_c, g_c) = run_2step(&m_ckpt);
    assert_close(&h1_c, &h1_p, 1e-5, 1e-5, "grad_checkpoint bptt h1");
    for ((name, pp), (_, pc)) in m_plain.named_parameters().into_iter().zip(m_ckpt.named_parameters()) {
        assert_close(g_c.get(&pc).unwrap(), g_p.get(&pp).unwrap(), 1e-4, 1e-4, &format!("ckpt grad {name}"));
    }

    // 2. AMP (`autocast` + `GradScaler`) 2-step BPTT training step (CPU + GPU if F16).
    let (ds, _, _, _) = build_delayed_cue_dataset(16);
    for dev in [
        Some(Device::Cpu),
        gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16)),
    ]
    .into_iter()
    .flatten()
    {
        let train_cfg = WorldTrainConfig {
            model: WorldModelConfig::new(
                WorldScale::TinyTest,
                [16, 16],
                2,
                WorldActionConfig::Discrete { num_actions: 2 },
            )
            .with_memory_channels(8),
            epochs: 1,
            batch_size: 2,
            bptt_steps: 2,
            amp: true,
            use_ema: false,
            device: dev,
            eval_every: 0,
            loader_workers: 0,
            ..WorldTrainConfig::default()
        };
        let mut trainer = WorldTrainer::new(train_cfg, ds.clone(), None).unwrap();
        let summary = trainer.train().unwrap();
        assert!(summary.final_train_loss.total.is_finite(), "AMP BPTT loss must be finite on {dev:?}");
    }

    // 3. Stateless `FlowWorldModel::predict_velocity_with_memory(..., Some(_))` must error.
    let stateless = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        ),
        &mut Rng::seed(7),
    )
    .unwrap();
    let t = Tensor::from_slice(&[0.5f32; 2], [2]).unwrap();
    let tau = Tensor::zeros([2]);
    assert!(
        stateless
            .predict_velocity_with_memory(&x0, &c0, &t, &tau, &a0, Some(&Tensor::zeros([2, 8, 2, 2])))
            .is_err()
    );

    // 4. `RolloutEngine` rejects mismatched `(memory_shape, memory_out)` contracts.
    struct BadMemModel {
        cfg: WorldModelConfig,
        advertise: bool,
        emit: bool,
    }
    impl Module for BadMemModel {}
    impl WorldModel for BadMemModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn memory_shape(&self, batch: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
            self.advertise.then_some([batch, 4, hw[0] / 8, hw[1] / 8])
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            c: &Tensor,
            t: &Tensor,
            u: &Tensor,
            a: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            self.predict_velocity_with_memory(x, c, t, u, a, None)
        }
        fn predict_velocity_with_memory(
            &self,
            x: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: Option<&Tensor>,
        ) -> folo_world::Result<VelocityOutput> {
            let (b, _, h, w) = x.dims4()?;
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x)?,
                reward: None,
                done_logits: None,
                memory_out: self.emit.then(|| Tensor::zeros([b, 4, h / 8, w / 8])),
            })
        }
    }
    let bad_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    let mut omitted = RolloutEngine::new(
        BadMemModel { cfg: bad_cfg.clone(), advertise: true, emit: false },
        SampleConfig::new(OdeSolver::Euler, 1),
        1,
    )
    .unwrap();
    assert!(omitted.step(&Action::Discrete(0)).is_err(), "stateful model omitting memory_out must error");
    let mut unexpected = RolloutEngine::new(
        BadMemModel { cfg: bad_cfg, advertise: false, emit: true },
        SampleConfig::new(OdeSolver::Euler, 1),
        1,
    )
    .unwrap();
    assert!(unexpected.step(&Action::Discrete(0)).is_err(), "stateless model emitting memory_out must error");

    // 5. `LatentFlowWorldModel` forwards `memory_shape` and `predict_velocity_with_memory` end-to-end.
    let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut Rng::seed(31)).unwrap();
    let lat_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_memory_channels(8);
    let lat_flow = FlowWorldModel::new(lat_cfg, &mut Rng::seed(32)).unwrap();
    let lat_world = LatentFlowWorldModel::new(lat_flow, vae).unwrap();
    // 32x32 / 4 (VAE) = 8x8 latent -> / 8 (UNet bottleneck) = 1x1 spatial memory grid.
    assert_eq!(lat_world.memory_shape(1, [8, 8]), Some([1, 8, 1, 1]));
    let mut lat_eng = RolloutEngine::new(lat_world, SampleConfig::new(OdeSolver::Euler, 1), 99).unwrap();
    assert_eq!(lat_eng.state().memory.as_ref().expect("latent memory").dims(), [1, 8, 1, 1]);
    let s = lat_eng.step(&Action::Discrete(1)).unwrap();
    assert_eq!(s.frame.dims(), [1, 3, 32, 32]);
    assert!(
        lat_eng.state().memory.as_ref().unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6),
        "LatentFlowWorldModel must advance recurrent memory on rollout step"
    );
}
