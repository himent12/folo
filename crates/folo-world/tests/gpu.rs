//! GPU parity, AMP training step, fused block traces, and `ForwardPlans::run_many` ODE replay tests.

#[path = "common/mod.rs"]
mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::Action;
use folo_nn::{AdaLNZero, Forward, Module, RoPE2d};
use folo_world::{
    AdaGnResBlock, DiTBlock, DiTWorldModel, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    SpatialCodec, WorldModel, WorldTrainConfig, WorldTrainer, WorldVae, WorldVaeConfig,
};

use common::{
    assert_close, assert_gpu_world_model_parity, assert_param_grads_close, assert_rollout_gpu_parity,
    clone_dit_model, clone_flow_model, copy_module_tensors, gpu, perturb_layers, record_env_dataset,
    tiny_cfg, tiny_dit_cfg, tiny_train_cfg,
};

fn to_gpu_dt(t: &Tensor, dev: Device, dt: DType, req_grad: bool) -> Tensor {
    let out = t.detach().to_device(dev).unwrap().to_dtype(dt).unwrap();
    if req_grad { out.detach().requires_grad_() } else { out }
}

fn sq_mean_pair(a: &Tensor, b: &Tensor) -> Tensor {
    a.to_dtype(DType::F32)
        .unwrap()
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&b.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
}

#[test]
fn color_feedback_gpu_matches_cpu_for_offsets_batches_and_both_storage_types() {
    let Some(dev) = gpu() else { return };
    let _guard = no_grad();
    let base = SampleConfig::default();
    let mut rng = Rng::seed(8001);
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !folo_core::backend::computes_f16(dev) {
            continue;
        }
        for (h, w) in [(1, 1), (1, 23), (19, 1), (17, 19), (33, 35)] {
            let raw = Tensor::randn([3, 3, h, w], 0., 0.05, &mut rng).to_dtype(dt).unwrap();
            let ctx = Tensor::randn([3, 9, h, w], 0., 0.04, &mut rng).to_dtype(dt).unwrap();
            for cfg in [base.with_color_feedback(true), base.with_motion_feedback(true)] {
                let sample = |device| {
                    let view = |t: &Tensor| t.to_device(device).unwrap().narrow(0, 1, 2).unwrap();
                    let raw = view(&raw);
                    let history = view(&ctx);
                    let (frame, unclamped) = cfg.finish_frame(raw.clone(), &history, true).unwrap();
                    assert_eq!(frame.dtype(), dt);
                    assert_eq!(frame.device(), device);
                    assert_close(&unclamped, &raw, 0., 0., "raw endpoint");
                    frame
                };
                let tol = if dt == DType::F16 { 1.3e-4 } else { 2e-6 };
                assert_close(&sample(dev), &sample(Device::Cpu), tol, 0., "local RGB feedback");
            }
        }
    }
}

#[test]
fn color_feedback_plans_separate_modes_and_replay_the_latest_context() {
    let Some(dev) = gpu() else { return };
    check_feedback_replay(dev, DType::F32, 1);
    if folo_core::backend::computes_f16(dev) {
        check_feedback_replay(dev, DType::F16, 2);
    }
}

fn check_feedback_replay(dev: Device, dt: DType, history: usize) {
    let _guard = no_grad();
    let mut model = FlowWorldModel::new(tiny_cfg(32, history, 5), &mut Rng::seed(72)).unwrap();
    model.to_dtype(dt).unwrap();
    model.to_device(dev).unwrap();
    model.eval();
    // The zero-initialized residual head predicts (1 - tau) * last frame.
    let base =
        SampleConfig::new(OdeSolver::Euler, 1).with_context_noise_level(0.5).with_deterministic_init(true);
    let mut engine = RolloutEngine::new(model, base, 88).unwrap();
    let mut changed = [false; 2];
    let options = [base.with_color_feedback(true), base.with_motion_feedback(true)];
    let tol = if dt == DType::F16 { 6.2e-5 } else { 2e-6 };
    // Each mode needs two sightings to record, then two fresh replays.
    for v in [0.02, -0.03, 0.015, -0.04] {
        let last = Tensor::full([1, 3, 32, 32], v).to_dtype(dt).unwrap();
        let ctx = if history == 1 {
            last.clone()
        } else {
            Tensor::cat(&[Tensor::full([1, 3, 32, 32], -1.5 * v).to_dtype(dt).unwrap(), last.clone()], 1)
                .unwrap()
        };
        for (i, cfg) in [options[0], base, options[1]].into_iter().enumerate() {
            engine.reset_tensor(ctx.clone(), Some(88)).unwrap();
            let step = engine.step_with_config(&Action::Discrete(1), &cfg).unwrap();
            let raw = step.raw_latent.to_device(Device::Cpu).unwrap();
            assert_eq!(raw.dtype(), dt);
            assert_close(
                &raw,
                &last.to_dtype(DType::F32).unwrap().mul_scalar(0.5).unwrap(),
                tol,
                0.,
                "current raw endpoint",
            );
            let expected = cfg
                .finish_frame(raw.to_dtype(DType::F32).unwrap(), &ctx.to_dtype(DType::F32).unwrap(), true)
                .unwrap()
                .0
                .to_dtype(dt)
                .unwrap();
            assert_close(&step.frame, &expected, tol, 0., "replayed color history");
            let next = engine.state().context.narrow(1, (history - 1) * 3, 3).unwrap();
            assert_close(&next, &expected, tol, 0., "next observation");
            if i != 1 {
                changed[i / 2] |= common::f32s(&raw.to_dtype(DType::F32).unwrap().clamp(-1., 1.).unwrap())
                    .iter()
                    .zip(common::f32s(&expected))
                    .any(|(a, b)| (a - b).abs() > 1e-4);
            }
        }
    }
    assert_eq!(changed, [true; 2]);
    assert_eq!(engine.plan_replays(), 6, "{:?}", engine.plan_refusal());
}

#[test]
fn motion_feedback_keeps_nan_proposals_out_of_neighbor_updates() {
    let Some(dev) = gpu() else { return };
    let _guard = no_grad();
    let mut values = [0.02f32; 75];
    values[12] = f32::NAN;
    let base = SampleConfig::default().with_motion_feedback(true);
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !folo_core::backend::computes_f16(dev) {
            continue;
        }
        let raw = Tensor::from_slice(&values, [1, 3, 5, 5]).unwrap().to_dtype(dt).unwrap();
        let ctx = Tensor::full([1, 6, 5, 5], 0.04).to_dtype(dt).unwrap();
        let eval = |device| {
            let x = raw.to_device(device).unwrap();
            let h = ctx.to_device(device).unwrap();
            common::f32s(&base.finish_frame(x, &h, true).unwrap().0)
        };
        let want = eval(Device::Cpu);
        let got = eval(dev);
        let initial = common::f32s(&raw);
        assert_eq!(want[11], initial[11], "adjacent pixel keeps proposal");
        assert_ne!(want[0], initial[0], "a distant correction remains active");
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            if i == 12 {
                assert!(a.is_nan() && b.is_nan());
            } else {
                let tol = if dt == DType::F16 { 6.2e-5 } else { 2e-6 };
                assert!((a - b).abs() <= tol, "{dt:?} sample {i}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn gpu_flow_world_model_parity_amp_train_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2026);
    let cpu_model =
        FlowWorldModel::new(tiny_cfg(32, 2, 5).with_reward_done(true), &mut Rng::seed(10)).unwrap();
    perturb_layers(&cpu_model, 2026, 0.1, &["out_conv.", "film.proj."]);
    let gpu_model = clone_flow_model(&cpu_model, dev);

    // 1. Forward & backward parity on GPU vs CPU.
    assert_gpu_world_model_parity(
        &cpu_model,
        &gpu_model,
        dev,
        32,
        None,
        &Tensor::from_slice(&[1u32, 4], [2]).unwrap(),
        2e-3,
        5e-3,
        &mut rng,
    );

    // 2. RolloutEngine GPU-vs-CPU parity & ForwardPlans replay (2-step Midpoint, 3-step Euler, L=1 repeated action).
    let mut ge = assert_rollout_gpu_parity(cpu_model, gpu_model, 32, 555, &mut rng);
    let before = ge.plan_replays();
    ge.set_sample_config(SampleConfig::new(OdeSolver::Euler, 3)).unwrap();
    for a in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)] {
        ge.step(&a).unwrap();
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
    let tcfg = WorldTrainConfig { lr0: 1e-3, amp: true, device: dev, ..tiny_train_cfg(32, 2, 9, 1) };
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

        let (xg, cg, gog) =
            (to_gpu_dt(&xc, dev, dt, true), to_gpu_dt(&cc, dev, dt, true), to_gpu_dt(&goc, dev, dt, false));
        let yg = blk.forward(&xg, &cg).unwrap();
        assert_eq!(yg.dtype(), dt);
        assert_close(&yg, &y_ref, atol, atol, &format!("adagn fwd {dt}"));
        let gg = yg.backward_with(&gog).unwrap();
        assert_close(gg.get(&xg).unwrap(), g_ref.get(&xc).unwrap(), gatol, gatol, &format!("adagn dx {dt}"));
        assert_close(gg.get(&cg).unwrap(), g_ref.get(&cc).unwrap(), gatol, gatol, &format!("adagn dc {dt}"));
        assert_param_grads_close(&blk_ref, &blk, &g_ref, &gg, gatol, true, &format!("adagn {dt}"));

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
        let g_c = sq_mean_pair(&dec_c, &lv_c).backward().unwrap();

        let img_g = to_gpu_dt(&img_c, dev, dt, true);
        let (mu_g, lv_g) = gpu_vae.encode_dist(&img_g).unwrap();
        let dec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
        assert_close(&mu_g, &mu_c, atol, atol, &format!("vae mu {dt}"));
        assert_close(&dec_g, &dec_c, atol, atol, &format!("vae dec {dt}"));
        let g_g = sq_mean_pair(&dec_g, &lv_g).backward().unwrap();
        assert_close(
            g_g.get(&img_g).unwrap(),
            g_c.get(&img_c).unwrap(),
            gatol,
            gatol,
            &format!("vae dimg {dt}"),
        );
        assert_param_grads_close(&cpu_vae, &gpu_vae, &g_c, &g_g, gatol, true, &format!("vae {dt}"));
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
    let has_f16 = folo_core::backend::computes_f16(dev);

    // 1. DiTBlock fused GPU fwd+bwd vs explicit unfused CPU composite.
    for &dt in if has_f16 { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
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

        let (xg, cg, gog) =
            (to_gpu_dt(&xc, dev, dt, true), to_gpu_dt(&cc, dev, dt, true), to_gpu_dt(&goc, dev, dt, false));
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
        assert_param_grads_close(&blk_ref, &blk, &g_ref, &gg, gatol, true, &format!("dit_blk {dt}"));
    }

    // 2. DiTWorldModel fused GPU fwd+bwd parity (F32, F16, AMP) + isolated dispatch trace & ForwardPlans.
    let dcfg = tiny_dit_cfg(16, 2, 5).with_reward_done(true);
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
    let gc = sq_mean_pair(&yc.velocity, yc.reward.as_ref().unwrap()).backward().unwrap();

    for &(dt, amp) in if has_f16 {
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
            to_gpu_dt(&xc, dev, dt, true),
            to_gpu_dt(&ctxc, dev, dt, false),
            to_gpu_dt(&tc, dev, dt, false),
            to_gpu_dt(&tauc, dev, dt, false),
            actc.to_device(dev).unwrap(),
        );
        let yg =
            folo_core::with_autocast(amp, || gdit.predict_velocity(&xg, &ctxg, &tg, &taug, &actg)).unwrap();
        let (atol, gatol) = if dt == DType::F16 || amp { (5e-2, 8e-2) } else { (3e-3, 4e-3) };
        assert_close(&yg.velocity, &yc.velocity, atol, atol, "dit vel");
        assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), atol, atol, "dit rew");
        let gg = sq_mean_pair(&yg.velocity, yg.reward.as_ref().unwrap()).backward().unwrap();
        assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), gatol, gatol, "dit dx");
        assert_param_grads_close(&cpu_dit, &gdit, &gc, &gg, gatol, false, "dit");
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
