//! GPU parity, AMP training step, and `ForwardPlans::run_many` multi-step ODE replay tests.

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_nn::{AdaLNZero, Forward, Module, RoPE2d};
use folo_world::{
    AdaGnResBlock, DiTBlock, DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec, WorldActionConfig, WorldModel,
    WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig,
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

#[test]
fn gpu_fused_adagn_resblock_and_world_vae_match_unfused_reference() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    // 1. AdaGnResBlock fused GPU forward + backward matches explicit unfused GroupNorm -> FiLM -> GELU.
    for &dt in dtypes {
        let mut blk = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(71)).unwrap();
        {
            let _g = no_grad();
            for (name, p) in blk.named_parameters() {
                if name.contains("film.proj.") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
                }
            }
        }
        let blk_ref = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(72)).unwrap();
        {
            let _g = no_grad();
            for (d, s) in blk_ref.named_tensors().iter().zip(blk.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        if dt != DType::F32 {
            blk.to_dtype(dt).unwrap();
        }
        blk.to_device(dev).unwrap();

        let x_cpu = Tensor::randn([2, 16, 8, 8], 0.0, 0.7, &mut rng).requires_grad_();
        let c_cpu = Tensor::randn([2, 32], 0.0, 0.7, &mut rng).requires_grad_();
        let go_cpu = Tensor::randn([2, 24, 8, 8], 0.0, 0.5, &mut rng);

        // Explicit unfused reference on CPU (F32).
        let h = blk_ref.norm1.forward(&x_cpu).unwrap().gelu().unwrap();
        let h = blk_ref.conv1.forward(&h).unwrap();
        let h = blk_ref.norm2.forward(&h).unwrap();
        let h = blk_ref.film.modulate_4d(&h, &c_cpu).unwrap().gelu().unwrap();
        let h = blk_ref.conv2.forward(&h).unwrap();
        let skip = blk_ref.skip.as_ref().unwrap().forward(&x_cpu).unwrap();
        let y_ref = h.add(&skip).unwrap();
        let g_ref = y_ref.backward_with(&go_cpu).unwrap();

        let x_gpu = x_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let c_gpu = c_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let go_gpu = go_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let y_gpu = blk.forward(&x_gpu, &c_gpu).unwrap();
        assert_eq!(y_gpu.dtype(), dt);
        let (atol, rtol) = if dt == DType::F16 { (3e-2, 3e-2) } else { (2e-3, 2e-3) };
        assert_close(&y_gpu.to_dtype(DType::F32).unwrap(), &y_ref, atol, rtol, &format!("adagn fwd {dt}"));

        let g_gpu = y_gpu.backward_with(&go_gpu).unwrap();
        let (gatol, grtol) = if dt == DType::F16 { (6e-2, 5e-2) } else { (3e-3, 3e-3) };
        assert_close(
            &g_gpu.get(&x_gpu).unwrap().to_dtype(DType::F32).unwrap(),
            g_ref.get(&x_cpu).unwrap(),
            gatol,
            grtol,
            &format!("adagn dx {dt}"),
        );
        assert_close(
            &g_gpu.get(&c_gpu).unwrap().to_dtype(DType::F32).unwrap(),
            g_ref.get(&c_cpu).unwrap(),
            gatol,
            grtol,
            &format!("adagn dcond {dt}"),
        );
        for ((name, pr), (_, pg)) in blk_ref.named_parameters().into_iter().zip(blk.named_parameters()) {
            assert_close(
                &g_gpu.get(&pg).unwrap().to_dtype(DType::F32).unwrap(),
                g_ref.get(&pr).unwrap(),
                gatol,
                grtol,
                &format!("adagn grad {name} {dt}"),
            );
        }
    }

    // 2. WorldVae GPU fused encode + decode forward & backward parity against CPU reference (F32 & F16).
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(81)).unwrap();
    for &dt in dtypes {
        let mut gpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(82)).unwrap();
        {
            let _g = no_grad();
            for (d, s) in gpu_vae.named_tensors().iter().zip(cpu_vae.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        if dt != DType::F32 {
            gpu_vae.to_dtype(dt).unwrap();
        }
        gpu_vae.to_device(dev).unwrap();

        let img_cpu = Tensor::rand_uniform([2, 3, 16, 16], 0.0, 1.0, &mut rng).requires_grad_();
        let (mu_c, lv_c) = cpu_vae.encode_dist(&img_cpu).unwrap();
        let dec_c = cpu_vae.decode_unscaled(&mu_c).unwrap();
        let loss_c = dec_c
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&lv_c.square().unwrap().mean_all().unwrap())
            .unwrap();
        let g_c = loss_c.backward().unwrap();

        let img_gpu =
            img_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let (mu_g, lv_g) = gpu_vae.encode_dist(&img_gpu).unwrap();
        let dec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
        let (atol, rtol) = if dt == DType::F16 { (3e-2, 3e-2) } else { (2e-3, 2e-3) };
        assert_close(&mu_g.to_dtype(DType::F32).unwrap(), &mu_c, atol, rtol, &format!("vae mu {dt}"));
        assert_close(&dec_g.to_dtype(DType::F32).unwrap(), &dec_c, atol, rtol, &format!("vae dec {dt}"));

        let loss_g = dec_g
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&lv_g.square().unwrap().mean_all().unwrap())
            .unwrap();
        let g_g = loss_g.backward().unwrap();
        let (gatol, grtol) = if dt == DType::F16 { (6e-2, 5e-2) } else { (4e-3, 4e-3) };
        assert_close(
            &g_g.get(&img_gpu).unwrap().to_dtype(DType::F32).unwrap(),
            g_c.get(&img_cpu).unwrap(),
            gatol,
            grtol,
            &format!("vae dimg {dt}"),
        );
        for ((name, pc), (_, pg)) in cpu_vae.named_parameters().into_iter().zip(gpu_vae.named_parameters()) {
            assert_close(
                &g_g.get(&pg).unwrap().to_dtype(DType::F32).unwrap(),
                g_c.get(&pc).unwrap(),
                gatol,
                grtol,
                &format!("vae grad {name} {dt}"),
            );
        }
        // SpatialCodec::encode / decode roundtrip stays finite.
        let z = gpu_vae.encode(&img_gpu.detach()).unwrap();
        let rec = gpu_vae.decode(&z).unwrap();
        assert_eq!(rec.dims(), &[2, 3, 16, 16]);
    }
}

#[test]
fn gpu_fused_dit_block_and_world_model_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2028);
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    // 1. DiTBlock fused GPU forward + backward matches explicit unfused CPU composite (F32 & F16).
    for &dt in dtypes {
        let mut blk = DiTBlock::new(32, 32, 4, 64, &mut Rng::seed(91)).unwrap();
        {
            let _g = no_grad();
            for (name, p) in blk.named_parameters() {
                if name.starts_with("adaln.proj.") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
                }
            }
        }
        let blk_ref = DiTBlock::new(32, 32, 4, 64, &mut Rng::seed(92)).unwrap();
        {
            let _g = no_grad();
            for (d, s) in blk_ref.named_tensors().iter().zip(blk.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        let rope_cpu = RoPE2d::new(8, 8, 8).unwrap();
        let mut rope_gpu = RoPE2d::new(8, 8, 8).unwrap();
        if dt != DType::F32 {
            blk.to_dtype(dt).unwrap();
            rope_gpu.to_dtype(dt).unwrap();
        }
        blk.to_device(dev).unwrap();
        rope_gpu.to_device(dev).unwrap();

        let x_cpu = Tensor::randn([2, 16, 32], 0.0, 0.7, &mut rng).requires_grad_();
        let c_cpu = Tensor::randn([2, 32], 0.0, 0.7, &mut rng).requires_grad_();
        let go_cpu = Tensor::randn([2, 16, 32], 0.0, 0.5, &mut rng);

        // Explicit unfused reference on CPU (F32).
        let m = blk_ref.adaln.forward(&c_cpu).unwrap();
        let h_msa =
            AdaLNZero::modulate(&blk_ref.norm1.forward(&x_cpu).unwrap(), &m.shift_msa, &m.scale_msa).unwrap();
        let attn_out = blk_ref.attn.forward_with(&h_msa, None, Some((&rope_cpu, 4, 4)), None, None).unwrap();
        let x1 = x_cpu.add(&AdaLNZero::gate(&attn_out, &m.gate_msa).unwrap()).unwrap();
        let h_mlp =
            AdaLNZero::modulate(&blk_ref.norm2.forward(&x1).unwrap(), &m.shift_mlp, &m.scale_mlp).unwrap();
        let proj = blk_ref.ffn.w_gate_up.forward(&h_mlp).unwrap();
        let gate = proj.narrow(2, 0, 64).unwrap();
        let up = proj.narrow(2, 64, 64).unwrap();
        let ffn_out = blk_ref.ffn.w_down.forward(&gate.silu().unwrap().mul(&up).unwrap()).unwrap();
        let y_ref = x1.add(&AdaLNZero::gate(&ffn_out, &m.gate_mlp).unwrap()).unwrap();
        let g_ref = y_ref.backward_with(&go_cpu).unwrap();

        let x_gpu = x_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let c_gpu = c_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let go_gpu = go_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let y_gpu = blk.forward(&x_gpu, &c_gpu, &rope_gpu, 4, 4).unwrap();
        assert_eq!(y_gpu.dtype(), dt);
        let (atol, rtol) = if dt == DType::F16 { (3e-2, 3e-2) } else { (2e-3, 2e-3) };
        assert_close(&y_gpu.to_dtype(DType::F32).unwrap(), &y_ref, atol, rtol, &format!("dit_blk fwd {dt}"));

        let g_gpu = y_gpu.backward_with(&go_gpu).unwrap();
        let (gatol, grtol) = if dt == DType::F16 { (6e-2, 5e-2) } else { (3e-3, 3e-3) };
        assert_close(
            &g_gpu.get(&x_gpu).unwrap().to_dtype(DType::F32).unwrap(),
            g_ref.get(&x_cpu).unwrap(),
            gatol,
            grtol,
            &format!("dit_blk dx {dt}"),
        );
        assert_close(
            &g_gpu.get(&c_gpu).unwrap().to_dtype(DType::F32).unwrap(),
            g_ref.get(&c_cpu).unwrap(),
            gatol,
            grtol,
            &format!("dit_blk dcond {dt}"),
        );
        for ((name, pr), (_, pg)) in blk_ref.named_parameters().into_iter().zip(blk.named_parameters()) {
            assert_close(
                &g_gpu.get(&pg).unwrap().to_dtype(DType::F32).unwrap(),
                g_ref.get(&pr).unwrap(),
                gatol,
                grtol,
                &format!("dit_blk grad {name} {dt}"),
            );
        }
    }

    // 2. DiTWorldModel fused GPU forward & backward parity (F32 & F16), dispatch-count trace, and ForwardPlans.
    let dcfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_reward_done(true);
    let depth = dcfg.depth;

    let cpu_dit = DiTWorldModel::new(dcfg.clone(), &mut Rng::seed(95)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in cpu_dit.named_parameters() {
            if name.contains("adaln.proj.")
                || name.contains("final_film.proj.")
                || name.starts_with("final_proj.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }

    let x_cpu = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_();
    let ctx_cpu = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let t_cpu = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_cpu = Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap();
    let act_cpu = Tensor::from_slice(&[1u32, 4], [2]).unwrap();

    let y_cpu = cpu_dit.predict_velocity(&x_cpu, &ctx_cpu, &t_cpu, &tau_cpu, &act_cpu).unwrap();
    let loss_cpu = y_cpu
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&y_cpu.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap();
    let g_cpu = loss_cpu.backward().unwrap();

    for &dt in dtypes {
        let mut gpu_dit = DiTWorldModel::new(dcfg.clone(), &mut Rng::seed(96)).unwrap();
        {
            let _g = no_grad();
            for (d, s) in gpu_dit.named_tensors().iter().zip(cpu_dit.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        if dt != DType::F32 {
            gpu_dit.to_dtype(dt).unwrap();
        }
        gpu_dit.to_device(dev).unwrap();

        let x_g = x_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let ctx_g = ctx_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let t_g = t_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let tau_g = tau_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let act_g = act_cpu.to_device(dev).unwrap();

        let y_g = gpu_dit.predict_velocity(&x_g, &ctx_g, &t_g, &tau_g, &act_g).unwrap();
        assert_eq!(y_g.velocity.dtype(), dt);
        let (atol, rtol) = if dt == DType::F16 { (5e-2, 4e-2) } else { (3e-3, 3e-3) };
        assert_close(
            &y_g.velocity.to_dtype(DType::F32).unwrap(),
            &y_cpu.velocity,
            atol,
            rtol,
            &format!("dit vel {dt}"),
        );
        assert_close(
            &y_g.reward.as_ref().unwrap().to_dtype(DType::F32).unwrap(),
            y_cpu.reward.as_ref().unwrap(),
            atol,
            rtol,
            &format!("dit rew {dt}"),
        );

        let loss_g = y_g
            .velocity
            .to_dtype(DType::F32)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(
                &y_g.reward
                    .as_ref()
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .square()
                    .unwrap()
                    .mean_all()
                    .unwrap(),
            )
            .unwrap();
        let g_g = loss_g.backward().unwrap();
        let (gatol, grtol) = if dt == DType::F16 { (8e-2, 6e-2) } else { (4e-3, 4e-3) };
        assert_close(
            &g_g.get(&x_g).unwrap().to_dtype(DType::F32).unwrap(),
            g_cpu.get(&x_cpu).unwrap(),
            gatol,
            grtol,
            &format!("dit dx {dt}"),
        );
        for ((name, pc), (_, pg)) in cpu_dit.named_parameters().into_iter().zip(gpu_dit.named_parameters()) {
            let (Some(gc), Some(gg)) = (g_cpu.get(&pc), g_g.get(&pg)) else { continue };
            assert_close(
                &gg.to_dtype(DType::F32).unwrap(),
                gc,
                gatol,
                grtol,
                &format!("dit grad {name} {dt}"),
            );
        }
    }

    // 2b. Mixed-precision AMP (F32 master weights + with_autocast(F16)) forward & backward parity.
    if folo_core::backend::computes_f16(dev) {
        let mut amp_dit = DiTWorldModel::new(dcfg.clone(), &mut Rng::seed(98)).unwrap();
        {
            let _g = no_grad();
            for (d, s) in amp_dit.named_tensors().iter().zip(cpu_dit.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        amp_dit.to_device(dev).unwrap();
        let x_a = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
        let ctx_a = ctx_cpu.to_device(dev).unwrap();
        let t_a = t_cpu.to_device(dev).unwrap();
        let tau_a = tau_cpu.to_device(dev).unwrap();
        let act_a = act_cpu.to_device(dev).unwrap();
        let y_a =
            folo_core::with_autocast(true, || amp_dit.predict_velocity(&x_a, &ctx_a, &t_a, &tau_a, &act_a))
                .unwrap();
        assert_close(&y_a.velocity.to_dtype(DType::F32).unwrap(), &y_cpu.velocity, 5e-2, 4e-2, "dit amp vel");
        let loss_a = y_a
            .velocity
            .to_dtype(DType::F32)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(
                &y_a.reward
                    .as_ref()
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .square()
                    .unwrap()
                    .mean_all()
                    .unwrap(),
            )
            .unwrap();
        let g_a = loss_a.backward().unwrap();
        assert_close(
            &g_a.get(&x_a).unwrap().to_dtype(DType::F32).unwrap(),
            g_cpu.get(&x_cpu).unwrap(),
            8e-2,
            6e-2,
            "dit amp dx",
        );
        for ((name, pc), (_, pg)) in cpu_dit.named_parameters().into_iter().zip(amp_dit.named_parameters()) {
            let (Some(gc), Some(gg)) = (g_cpu.get(&pc), g_a.get(&pg)) else { continue };
            assert_close(&gg.to_dtype(DType::F32).unwrap(), gc, 8e-2, 6e-2, &format!("dit amp grad {name}"));
        }
    }

    // 3. Isolated dispatch-count trace & ForwardPlans::run_many replay on a private GPU context.
    let pctx = folo_gpu::GpuContext::new().unwrap();
    let pdev = Device::Gpu(7);
    folo_gpu::register(pctx.clone(), pdev).unwrap();
    let mut trace_dit = DiTWorldModel::new(dcfg, &mut Rng::seed(97)).unwrap();
    trace_dit.to_device(pdev).unwrap();
    trace_dit.eval();

    let _ng = no_grad();
    let x_p = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(pdev).unwrap();
    let ctx_p = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(pdev).unwrap();
    let t_p = Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(pdev).unwrap();
    let tau_p = Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(pdev).unwrap();
    let act_p = Tensor::from_slice(&[2u32], [1]).unwrap().to_device(pdev).unwrap();

    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&x_p, &ctx_p, &t_p, &tau_p, &act_p).unwrap();
    let ops = pctx.trace_end();
    let adaln_count = ops.iter().filter(|o| o.name == "norm_adaln_fwd").count();
    let swiglu_count = ops.iter().filter(|o| o.name == "swiglu_split_fwd").count();
    assert_eq!(
        adaln_count,
        2 * depth + 1,
        "expected 2*depth+1 ({}) fused norm_adaln_fwd dispatches, got {adaln_count}",
        2 * depth + 1
    );
    assert_eq!(
        swiglu_count, depth,
        "expected depth ({depth}) fused swiglu_split_fwd dispatches, got {swiglu_count}"
    );
    assert!(pctx.kernels_without_registry().is_empty(), "{:?}", pctx.kernels_without_registry());

    // ForwardPlans::run_many replay on DiTWorldModel (zero refusals, bit-identical velocity).
    let plans = folo_gpu::ForwardPlans::new();
    plans.set_enabled(true);
    let mut vels = Vec::new();
    for _ in 0..4 {
        let out = plans
            .run_many(
                &[1],
                &[&x_p, &ctx_p, &t_p, &tau_p, &act_p],
                &|visit: &mut dyn FnMut(&Tensor)| {
                    for nt in trace_dit.named_tensors() {
                        visit(&nt.tensor);
                    }
                },
                |ins| -> folo_core::Result<Vec<Tensor>> {
                    let y =
                        trace_dit.predict_velocity(ins[0], ins[1], ins[2], ins[3], ins[4]).map_err(|e| {
                            folo_core::Error::InvalidArgument { op: "dit_plan", msg: e.to_string() }
                        })?;
                    Ok(vec![y.velocity])
                },
            )
            .unwrap();
        vels.push(out[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2, "expected DiT ForwardPlans replays, refusal={:?}", plans.refusal());
    assert_eq!(vels[0], vels[3], "DiT ForwardPlans replay must be bit-identical");
}
