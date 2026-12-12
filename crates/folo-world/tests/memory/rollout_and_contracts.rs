//! Rollout state branching, GPU `ForwardPlans::run_many` parity (`L=1` and `L>1`),
//! `grad_checkpoint` BPTT parity, AMP BPTT, and strict `(memory_shape, memory_out)` contracts.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig, VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale,
    WorldTrainConfig, WorldTrainer, WorldVae, WorldVaeConfig,
};

use super::build_delayed_cue_dataset;
use super::common::{assert_close, bits, copy_module_tensors, gpu, perturb_layers};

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
    let cpu_m = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(21)).unwrap();
    perturb_layers(&cpu_m, 314, 0.15, &["out_conv.", "film.proj.", "fuse_out"]);

    let mut ce = RolloutEngine::new(cpu_m, SampleConfig::new(OdeSolver::Euler, 2), 777).unwrap();
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    ce.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
    let im = ce.state().memory.as_ref().unwrap();
    assert!(im.dims() == [1, 16, 4, 4] && im.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    let s1 = ce.step(&Action::Discrete(1)).unwrap();
    assert!(ce.state().memory.as_ref().unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-5));
    let snap = ce.fork_state();
    let (s2a, s3a) = (ce.step(&Action::Discrete(2)).unwrap(), ce.step(&Action::Discrete(3)).unwrap());
    let ma = ce.state().memory.as_ref().unwrap().clone();
    ce.restore_state(snap).unwrap();
    let (s2b, s3b) = (ce.step(&Action::Discrete(2)).unwrap(), ce.step(&Action::Discrete(3)).unwrap());
    assert_eq!(
        (bits(&s2a.frame), bits(&s3a.frame), bits(&ma)),
        (bits(&s2b.frame), bits(&s3b.frame), bits(ce.state().memory.as_ref().unwrap()))
    );

    ce.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
    assert!(ce.state().memory.as_ref().unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
    assert_eq!(bits(&s1.frame), bits(&ce.step(&Action::Discrete(1)).unwrap().frame));

    // restore_state validation errors (stateful & stateless).
    for bad_mem in [
        None,
        Some(Tensor::zeros([1, 8, 4, 4])),
        Some(Tensor::zeros_with([1, 16, 4, 4], DType::F16, Device::Cpu).unwrap()),
    ] {
        let mut st = ce.fork_state();
        st.memory = bad_mem;
        assert!(ce.restore_state(st).is_err());
    }
    let mut sl_eng = RolloutEngine::new(
        FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: 5 },
            ),
            &mut Rng::seed(22),
        )
        .unwrap(),
        SampleConfig::new(OdeSolver::Euler, 1),
        1,
    )
    .unwrap();
    let mut bad_sl = sl_eng.fork_state();
    bad_sl.memory = Some(Tensor::zeros([1, 16, 4, 4]));
    assert!(sl_eng.state().memory.is_none() && sl_eng.restore_state(bad_sl).is_err());

    // GPU 2-step BPTT parity + RolloutEngine ForwardPlans::run_many (L=2 & L=1).
    let Some(dev) = gpu() else { return };
    let mut gpu_m = FlowWorldModel::new(cfg, &mut Rng::seed(999)).unwrap();
    copy_module_tensors(&gpu_m, ce.model());
    gpu_m.to_device(dev).unwrap();

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (x0, x1, c0, c1, a0, a1) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::from_slice(&[1u32, 2, 3, 4], [2, 2]).unwrap(),
        Tensor::from_slice(&[2u32, 3, 4, 0], [2, 2]).unwrap(),
    );
    let (mut rc, mut rg) = (Rng::seed(404), Rng::seed(404));
    let (l0c, h0c) =
        obj.compute_loss_with_memory(ce.model(), &x0, &c0, &a0, None, None, None, &mut rc).unwrap();
    let (l1c, h1c) =
        obj.compute_loss_with_memory(ce.model(), &x1, &c1, &a1, None, None, h0c.as_ref(), &mut rc).unwrap();
    let gc = l0c.total.add(&l1c.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap();
    let (l0g, h0g) = obj
        .compute_loss_with_memory(
            &gpu_m,
            &x0.to_device(dev).unwrap(),
            &c0.to_device(dev).unwrap(),
            &a0.to_device(dev).unwrap(),
            None,
            None,
            None,
            &mut rg,
        )
        .unwrap();
    let (l1g, h1g) = obj
        .compute_loss_with_memory(
            &gpu_m,
            &x1.to_device(dev).unwrap(),
            &c1.to_device(dev).unwrap(),
            &a1.to_device(dev).unwrap(),
            None,
            None,
            h0g.as_ref(),
            &mut rg,
        )
        .unwrap();
    assert_close(h1g.as_ref().unwrap(), h1c.as_ref().unwrap(), 3e-3, 3e-3, "gpu bptt h1");
    let gg = l0g.total.add(&l1g.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap();
    for ((n, pc), (_, pg)) in ce.model().named_parameters().into_iter().zip(gpu_m.named_parameters()) {
        if n.starts_with("mid.memory.") {
            assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 8e-3, 8e-3, &n);
        }
    }

    let mut ge = RolloutEngine::new(gpu_m, SampleConfig::new(OdeSolver::Euler, 2), 777).unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
    ge.reset_tensor(init_ctx, Some(777)).unwrap();
    for a in [1, 2, 3, 4] {
        let (sc, sg) = (ce.step(&Action::Discrete(a)).unwrap(), ge.step(&Action::Discrete(a)).unwrap());
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, "gpu frame");
        assert_close(
            ge.state().memory.as_ref().unwrap(),
            ce.state().memory.as_ref().unwrap(),
            5e-3,
            5e-3,
            "gpu mem",
        );
    }
    assert!(ge.plan_replays() >= 2, "refusal={:?}", ge.plan_refusal());

    // L=1 + memory_channels>0 repeated-action GPU ForwardPlans replay + fork/restore.
    let mut mc1 = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            1,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(8),
        &mut Rng::seed(55),
    )
    .unwrap();
    mc1.to_device(dev).unwrap();
    let mut ec1 = RolloutEngine::new(mc1, SampleConfig::new(OdeSolver::Euler, 1), 888).unwrap();
    ec1.reset_tensor(Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng), Some(888)).unwrap();
    let _ = ec1.step(&Action::Discrete(1)).unwrap();
    let snap1 = ec1.fork_state();
    let ra: Vec<_> = (0..3).map(|_| bits(&ec1.step(&Action::Discrete(1)).unwrap().frame)).collect();
    let m1a = bits(ec1.state().memory.as_ref().unwrap());
    assert!(ec1.plan_replays() >= 2, "refusal={:?}", ec1.plan_refusal());
    ec1.restore_state(snap1).unwrap();
    let rb: Vec<_> = (0..3).map(|_| bits(&ec1.step(&Action::Discrete(1)).unwrap().frame)).collect();
    assert_eq!((ra, m1a), (rb, bits(ec1.state().memory.as_ref().unwrap())));
}

#[test]
fn grad_checkpoint_amp_and_strict_memory_contracts() {
    let mut rng = Rng::seed(2025);
    let bcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8);
    let m_plain = FlowWorldModel::new(bcfg.clone(), &mut Rng::seed(61)).unwrap();
    perturb_layers(&m_plain, 2025, 0.25, &["out_conv.", "fuse_out"]);
    let mut ccfg = bcfg;
    ccfg.grad_checkpoint = true;
    let m_ckpt = FlowWorldModel::new(ccfg, &mut Rng::seed(61)).unwrap();
    copy_module_tensors(&m_ckpt, &m_plain);

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (x0, x1, c0, c1, a0, a1) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
        Tensor::from_slice(&[1u32, 2, 3, 0], [2, 2]).unwrap(),
    );
    let run2 = |m: &FlowWorldModel| {
        let mut r = Rng::seed(99);
        let (l0, h0) = obj.compute_loss_with_memory(m, &x0, &c0, &a0, None, None, None, &mut r).unwrap();
        let (l1, h1) =
            obj.compute_loss_with_memory(m, &x1, &c1, &a1, None, None, h0.as_ref(), &mut r).unwrap();
        (h1.unwrap(), l0.total.add(&l1.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap())
    };
    let ((hp, gp), (hc, gc)) = (run2(&m_plain), run2(&m_ckpt));
    assert_close(&hc, &hp, 1e-5, 1e-5, "ckpt h1");
    for ((n, pp), (_, pc)) in m_plain.named_parameters().into_iter().zip(m_ckpt.named_parameters()) {
        assert_close(gc.get(&pc).unwrap(), gp.get(&pp).unwrap(), 1e-4, 1e-4, &n);
    }

    // AMP 2-step BPTT (CPU + F16 GPU).
    let (ds, _, _, _) = build_delayed_cue_dataset(16);
    for dev in [
        Some(Device::Cpu),
        gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16)),
    ]
    .into_iter()
    .flatten()
    {
        let s = WorldTrainer::new(
            WorldTrainConfig {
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
                ..Default::default()
            },
            ds.clone(),
            None,
        )
        .unwrap()
        .train()
        .unwrap();
        assert!(s.final_train_loss.total.is_finite());
    }

    // Stateless memory rejection + mismatched (memory_shape, memory_out) contracts.
    let sl = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        ),
        &mut Rng::seed(7),
    )
    .unwrap();
    assert!(
        sl.predict_velocity_with_memory(
            &x0,
            &c0,
            &Tensor::from_slice(&[0.5f32; 2], [2]).unwrap(),
            &Tensor::zeros([2]),
            &a0,
            Some(&Tensor::zeros([2, 8, 2, 2]))
        )
        .is_err()
    );

    struct BadMem {
        cfg: WorldModelConfig,
        advertise: bool,
        emit: bool,
    }
    impl Module for BadMem {}
    impl WorldModel for BadMem {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn memory_shape(&self, b: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
            self.advertise.then_some([b, 4, hw[0] / 8, hw[1] / 8])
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
    for (adv, emit) in [(true, false), (false, true)] {
        assert!(
            RolloutEngine::new(
                BadMem { cfg: bad_cfg.clone(), advertise: adv, emit },
                SampleConfig::new(OdeSolver::Euler, 1),
                1
            )
            .unwrap()
            .step(&Action::Discrete(0))
            .is_err()
        );
    }

    // LatentFlowWorldModel forwards memory_shape & memory_out.
    let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut Rng::seed(31)).unwrap();
    let lat_w = LatentFlowWorldModel::new(
        FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: 3 },
            )
            .with_latent_channels(4)
            .with_memory_channels(8),
            &mut Rng::seed(32),
        )
        .unwrap(),
        vae,
    )
    .unwrap();
    assert_eq!(lat_w.memory_shape(1, [8, 8]), Some([1, 8, 1, 1]));
    let mut le = RolloutEngine::new(lat_w, SampleConfig::new(OdeSolver::Euler, 1), 99).unwrap();
    assert_eq!(le.state().memory.as_ref().unwrap().dims(), [1, 8, 1, 1]);
    assert!(
        le.step(&Action::Discrete(1)).unwrap().frame.dims() == [1, 3, 32, 32]
            && le.state().memory.as_ref().unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6)
    );
}
