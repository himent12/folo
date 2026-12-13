//! GPU parity, AMP training step, fused block traces, and `ForwardPlans::run_many` ODE replay tests.

#[path = "common/mod.rs"]
mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::Action;
use folo_nn::{AdaLNZero, Forward, Module, RoPE2d};
use folo_world::{
    AdaGnResBlock, DiTBlock, DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec, WorldActionConfig, WorldModel,
    WorldOptimizerChoice, WorldTrainConfig, WorldTrainer, WorldVae, WorldVaeConfig,
};

use common::{
    assert_close, clone_dit_model, clone_flow_model, copy_module_tensors, gpu, perturb_layers,
    record_env_dataset, tiny_cfg,
};

#[test]
fn gpu_flow_world_model_parity_amp_train_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2026);
    let cpu_model =
        FlowWorldModel::new(tiny_cfg(32, 2, 5).with_reward_done(true), &mut Rng::seed(10)).unwrap();
    perturb_layers(&cpu_model, 2026, 0.1, &["out_conv.", "film.proj."]);
    let gpu_model = clone_flow_model(&cpu_model, dev);

    // 1. Forward & backward parity on GPU vs CPU.
    let (xc, ctxc) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (tc, tauc, actc) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 4], [2]).unwrap(),
    );
    let (xg, ctxg, tg, taug, actg) = (
        xc.detach().to_device(dev).unwrap().requires_grad_(),
        ctxc.to_device(dev).unwrap(),
        tc.to_device(dev).unwrap(),
        tauc.to_device(dev).unwrap(),
        actc.to_device(dev).unwrap(),
    );
    let yc = cpu_model.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let yg = gpu_model.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
    assert_close(&yg.velocity, &yc.velocity, 2e-3, 2e-3, "gpu vel");
    assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), 2e-3, 2e-3, "gpu rew");
    assert_close(yg.done_logits.as_ref().unwrap(), yc.done_logits.as_ref().unwrap(), 2e-3, 2e-3, "gpu done");

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (rewc, donec) =
        (Tensor::from_slice(&[1.0f32, -0.25], [2]).unwrap(), Tensor::from_slice(&[0u8, 1], [2]).unwrap());
    let (rewg, doneg) = (rewc.to_device(dev).unwrap(), donec.to_device(dev).unwrap());
    let lc = obj
        .compute_loss(&cpu_model, &xc.detach(), &ctxc, &actc, Some(&rewc), Some(&donec), &mut Rng::seed(33))
        .unwrap();
    let lg = obj
        .compute_loss(&gpu_model, &xg.detach(), &ctxg, &actg, Some(&rewg), Some(&doneg), &mut Rng::seed(33))
        .unwrap();
    assert!((lg.total_value - lc.total_value).abs() < 2e-3);
    let (gc, gg) = (lc.total.backward().unwrap(), lg.total.backward().unwrap());
    for ((name, pc), (_, pg)) in cpu_model.named_parameters().into_iter().zip(gpu_model.named_parameters()) {
        assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 5e-3, 5e-3, &format!("gpu grad {name}"));
    }

    // 2. RolloutEngine GPU-vs-CPU parity & ForwardPlans replay (2-step Midpoint, 3-step Euler, L=1 repeated action).
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let mut ce = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    let mut ge = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(555)).unwrap();
    ge.reset_tensor(init_ctx, Some(555)).unwrap();
    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)];
    for (i, a) in actions.iter().enumerate() {
        assert_close(
            &ge.step(a).unwrap().frame,
            &ce.step(a).unwrap().frame,
            5e-3,
            5e-3,
            &format!("midpoint {i}"),
        );
    }
    let before = ge.plan_replays();
    assert!(before >= 1, "refusal={:?}", ge.plan_refusal());
    ge.set_sample_config(SampleConfig::new(OdeSolver::Euler, 3)).unwrap();
    for a in &actions {
        ge.step(a).unwrap();
    }
    assert!(ge.plan_replays() > before);

    let mut gpu_l1 = FlowWorldModel::new(tiny_cfg(32, 1, 4), &mut Rng::seed(29)).unwrap();
    gpu_l1.to_device(dev).unwrap();
    let mut eng_l1 = RolloutEngine::new(gpu_l1, SampleConfig::new(OdeSolver::Euler, 1), 99).unwrap();
    eng_l1.reset_tensor(Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng), Some(99)).unwrap();
    for _ in 0..4 {
        eng_l1.step(&Action::Discrete(2)).unwrap();
    }
    assert!(eng_l1.plan_replays() >= 2);

    // 3. AMP training step on GPU.
    let ds = record_env_dataset("arena", 32, 1, 8, 19, Split::Train);
    let tcfg = WorldTrainConfig {
        model: tiny_cfg(32, 2, 9).with_reward_done(true),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 1,
        batch_size: 4,
        lr0: 1e-3,
        amp: true,
        use_ema: true,
        device: dev,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    };
    let sum = WorldTrainer::new(tcfg, ds, None).unwrap().train().unwrap();
    assert!(sum.epochs_completed == 1 && sum.final_train_loss.total.is_finite() && sum.steps_completed >= 1);
}

#[test]
fn gpu_fused_adagn_resblock_and_world_vae_match_unfused_reference() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dtypes {
        let (atol, gatol) = if dt == DType::F16 { (3e-2, 6e-2) } else { (2e-3, 4e-3) };
        // 1. AdaGnResBlock fused GPU fwd+bwd vs explicit unfused CPU reference.
        let mut blk = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(71)).unwrap();
        perturb_layers(&blk, 2027, 0.2, &["film.proj."]);
        let blk_ref = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(72)).unwrap();
        copy_module_tensors(&blk_ref, &blk);
        if dt != DType::F32 {
            blk.to_dtype(dt).unwrap();
        }
        blk.to_device(dev).unwrap();

        let (xc, cc, goc) = (
            Tensor::randn([2, 16, 8, 8], 0.0, 0.7, &mut rng).requires_grad_(),
            Tensor::randn([2, 32], 0.0, 0.7, &mut rng).requires_grad_(),
            Tensor::randn([2, 24, 8, 8], 0.0, 0.5, &mut rng),
        );
        let h = blk_ref.conv1.forward(&blk_ref.norm1.forward(&xc).unwrap().gelu().unwrap()).unwrap();
        let h = blk_ref
            .conv2
            .forward(
                &blk_ref.film.modulate_4d(&blk_ref.norm2.forward(&h).unwrap(), &cc).unwrap().gelu().unwrap(),
            )
            .unwrap();
        let y_ref = h.add(&blk_ref.skip.as_ref().unwrap().forward(&xc).unwrap()).unwrap();
        let g_ref = y_ref.backward_with(&goc).unwrap();

        let (xg, cg, gog) = (
            xc.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_(),
            cc.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_(),
            goc.to_device(dev).unwrap().to_dtype(dt).unwrap(),
        );
        let yg = blk.forward(&xg, &cg).unwrap();
        assert_eq!(yg.dtype(), dt);
        assert_close(&yg, &y_ref, atol, atol, &format!("adagn fwd {dt}"));
        let gg = yg.backward_with(&gog).unwrap();
        assert_close(gg.get(&xg).unwrap(), g_ref.get(&xc).unwrap(), gatol, gatol, &format!("adagn dx {dt}"));
        assert_close(gg.get(&cg).unwrap(), g_ref.get(&cc).unwrap(), gatol, gatol, &format!("adagn dc {dt}"));
        for ((name, pr), (_, pg)) in blk_ref.named_parameters().into_iter().zip(blk.named_parameters()) {
            assert_close(
                gg.get(&pg).unwrap(),
                g_ref.get(&pr).unwrap(),
                gatol,
                gatol,
                &format!("adagn {name} {dt}"),
            );
        }

        // 2. WorldVae GPU fwd+bwd parity vs CPU.
        let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8);
        let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(81)).unwrap();
        let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(82)).unwrap();
        copy_module_tensors(&gpu_vae, &cpu_vae);
        if dt != DType::F32 {
            gpu_vae.to_dtype(dt).unwrap();
        }
        gpu_vae.to_device(dev).unwrap();

        let img_c = Tensor::rand_uniform([2, 3, 16, 16], 0.0, 1.0, &mut rng).requires_grad_();
        let (mu_c, lv_c) = cpu_vae.encode_dist(&img_c).unwrap();
        let dec_c = cpu_vae.decode_unscaled(&mu_c).unwrap();
        let g_c = dec_c
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&lv_c.square().unwrap().mean_all().unwrap())
            .unwrap()
            .backward()
            .unwrap();

        let img_g = img_c.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let (mu_g, lv_g) = gpu_vae.encode_dist(&img_g).unwrap();
        let dec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
        assert_close(&mu_g, &mu_c, atol, atol, &format!("vae mu {dt}"));
        assert_close(&dec_g, &dec_c, atol, atol, &format!("vae dec {dt}"));
        let g_g = dec_g
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&lv_g.square().unwrap().mean_all().unwrap())
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            g_g.get(&img_g).unwrap(),
            g_c.get(&img_c).unwrap(),
            gatol,
            gatol,
            &format!("vae dimg {dt}"),
        );
        for ((name, pc), (_, pg)) in cpu_vae.named_parameters().into_iter().zip(gpu_vae.named_parameters()) {
            assert_close(
                g_g.get(&pg).unwrap(),
                g_c.get(&pc).unwrap(),
                gatol,
                gatol,
                &format!("vae {name} {dt}"),
            );
        }
        assert_eq!(
            gpu_vae.decode(&gpu_vae.encode(&img_g.detach()).unwrap()).unwrap().dims(),
            &[2, 3, 16, 16]
        );
    }
}

#[test]
fn gpu_fused_dit_block_and_world_model_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2028);
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    // 1. DiTBlock fused GPU fwd+bwd vs explicit unfused CPU composite.
    for &dt in dtypes {
        let (atol, gatol) = if dt == DType::F16 { (3e-2, 6e-2) } else { (2e-3, 3e-3) };
        let mut blk = DiTBlock::new(32, 32, 4, 64, &mut Rng::seed(91)).unwrap();
        perturb_layers(&blk, 2028, 0.2, &["adaln.proj."]);
        let blk_ref = DiTBlock::new(32, 32, 4, 64, &mut Rng::seed(92)).unwrap();
        copy_module_tensors(&blk_ref, &blk);
        let (rope_c, mut rope_g) = (RoPE2d::new(8, 8, 8).unwrap(), RoPE2d::new(8, 8, 8).unwrap());
        if dt != DType::F32 {
            blk.to_dtype(dt).unwrap();
            rope_g.to_dtype(dt).unwrap();
        }
        blk.to_device(dev).unwrap();
        rope_g.to_device(dev).unwrap();

        let (xc, cc, goc) = (
            Tensor::randn([2, 16, 32], 0.0, 0.7, &mut rng).requires_grad_(),
            Tensor::randn([2, 32], 0.0, 0.7, &mut rng).requires_grad_(),
            Tensor::randn([2, 16, 32], 0.0, 0.5, &mut rng),
        );
        let m = blk_ref.adaln.forward(&cc).unwrap();
        let h_msa =
            AdaLNZero::modulate(&blk_ref.norm1.forward(&xc).unwrap(), &m.shift_msa, &m.scale_msa).unwrap();
        let x1 = xc
            .add(
                &AdaLNZero::gate(
                    &blk_ref.attn.forward_with(&h_msa, None, Some((&rope_c, 4, 4)), None, None).unwrap(),
                    &m.gate_msa,
                )
                .unwrap(),
            )
            .unwrap();
        let proj = blk_ref
            .ffn
            .w_gate_up
            .forward(
                &AdaLNZero::modulate(&blk_ref.norm2.forward(&x1).unwrap(), &m.shift_mlp, &m.scale_mlp)
                    .unwrap(),
            )
            .unwrap();
        let ffn_out = blk_ref
            .ffn
            .w_down
            .forward(
                &proj
                    .narrow(2, 0, 64)
                    .unwrap()
                    .silu()
                    .unwrap()
                    .mul(&proj.narrow(2, 64, 64).unwrap())
                    .unwrap(),
            )
            .unwrap();
        let y_ref = x1.add(&AdaLNZero::gate(&ffn_out, &m.gate_mlp).unwrap()).unwrap();
        let g_ref = y_ref.backward_with(&goc).unwrap();

        let (xg, cg, gog) = (
            xc.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_(),
            cc.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_(),
            goc.to_device(dev).unwrap().to_dtype(dt).unwrap(),
        );
        let yg = blk.forward(&xg, &cg, &rope_g, 4, 4).unwrap();
        assert_eq!(yg.dtype(), dt);
        assert_close(&yg, &y_ref, atol, atol, &format!("dit_blk fwd {dt}"));
        let gg = yg.backward_with(&gog).unwrap();
        assert_close(
            gg.get(&xg).unwrap(),
            g_ref.get(&xc).unwrap(),
            gatol,
            gatol,
            &format!("dit_blk dx {dt}"),
        );
        assert_close(
            gg.get(&cg).unwrap(),
            g_ref.get(&cc).unwrap(),
            gatol,
            gatol,
            &format!("dit_blk dc {dt}"),
        );
        for ((name, pr), (_, pg)) in blk_ref.named_parameters().into_iter().zip(blk.named_parameters()) {
            assert_close(
                gg.get(&pg).unwrap(),
                g_ref.get(&pr).unwrap(),
                gatol,
                gatol,
                &format!("dit_blk {name} {dt}"),
            );
        }
    }

    // 2. DiTWorldModel fused GPU fwd+bwd parity (F32, F16, AMP) + isolated dispatch trace & ForwardPlans.
    let dcfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_reward_done(true);
    let depth = dcfg.depth;
    let cpu_dit = DiTWorldModel::new(dcfg.clone(), &mut Rng::seed(95)).unwrap();
    perturb_layers(&cpu_dit, 2028, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);

    let (xc, ctxc) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (tc, tauc, actc) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 4], [2]).unwrap(),
    );
    let yc = cpu_dit.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let gc = yc
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&yc.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();

    for &(dt, amp) in if folo_core::backend::computes_f16(dev) {
        &[(DType::F32, false), (DType::F16, false), (DType::F32, true)][..]
    } else {
        &[(DType::F32, false)][..]
    } {
        let mut gdit = clone_dit_model(&cpu_dit, Device::Cpu);
        if dt != DType::F32 {
            gdit.to_dtype(dt).unwrap();
        }
        gdit.to_device(dev).unwrap();
        let (xg, ctxg, tg, taug, actg) = (
            xc.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_(),
            ctxc.to_device(dev).unwrap().to_dtype(dt).unwrap(),
            tc.to_device(dev).unwrap().to_dtype(dt).unwrap(),
            tauc.to_device(dev).unwrap().to_dtype(dt).unwrap(),
            actc.to_device(dev).unwrap(),
        );
        let yg =
            folo_core::with_autocast(amp, || gdit.predict_velocity(&xg, &ctxg, &tg, &taug, &actg)).unwrap();
        let (atol, gatol) = if dt == DType::F16 || amp { (5e-2, 8e-2) } else { (3e-3, 4e-3) };
        assert_close(&yg.velocity, &yc.velocity, atol, atol, "dit vel");
        assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), atol, atol, "dit rew");
        let gg = yg
            .velocity
            .to_dtype(DType::F32)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(
                &yg.reward
                    .as_ref()
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .square()
                    .unwrap()
                    .mean_all()
                    .unwrap(),
            )
            .unwrap()
            .backward()
            .unwrap();
        assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), gatol, gatol, "dit dx");
        for ((name, pc), (_, pg)) in cpu_dit.named_parameters().into_iter().zip(gdit.named_parameters()) {
            if let (Some(g_ref), Some(g_got)) = (gc.get(&pc), gg.get(&pg)) {
                assert_close(g_got, g_ref, gatol, gatol, &format!("dit {name}"));
            }
        }
    }

    // Isolated dispatch trace & ForwardPlans::run_many replay on private GPU context.
    let pctx = folo_gpu::GpuContext::new().unwrap();
    let pdev = Device::Gpu(7);
    folo_gpu::register(pctx.clone(), pdev).unwrap();
    let mut trace_dit = DiTWorldModel::new(dcfg, &mut Rng::seed(97)).unwrap();
    trace_dit.to_device(pdev).unwrap();
    trace_dit.eval();
    let _ng = no_grad();
    let (xp, ctxp, tp, taup, actp) = (
        Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(pdev).unwrap(),
        Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(pdev).unwrap(),
        Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(pdev).unwrap(),
        Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(pdev).unwrap(),
        Tensor::from_slice(&[2u32], [1]).unwrap().to_device(pdev).unwrap(),
    );
    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let ops = pctx.trace_end();
    assert_eq!(ops.iter().filter(|o| o.name == "norm_adaln_fwd").count(), 2 * depth + 1);
    assert_eq!(ops.iter().filter(|o| o.name == "swiglu_split_fwd").count(), depth);
    assert!(pctx.kernels_without_registry().is_empty());

    let plans = folo_gpu::ForwardPlans::new();
    plans.set_enabled(true);
    let mut vels = Vec::new();
    for _ in 0..4 {
        let out = plans
            .run_many(
                &[1],
                &[&xp, &ctxp, &tp, &taup, &actp],
                &|v| {
                    for nt in trace_dit.named_tensors() {
                        v(&nt.tensor);
                    }
                },
                |ins| {
                    let y =
                        trace_dit.predict_velocity(ins[0], ins[1], ins[2], ins[3], ins[4]).map_err(|e| {
                            folo_core::Error::InvalidArgument { op: "dit_plan", msg: e.to_string() }
                        })?;
                    Ok::<Vec<Tensor>, folo_core::Error>(vec![y.velocity])
                },
            )
            .unwrap();
        vels.push(out[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2 && vels[0] == vels[3]);
}
