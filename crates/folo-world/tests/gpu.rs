//! GPU parity, AMP training step, fused block traces, and `ForwardPlans::run_many` ODE replay tests.

#[path = "common/mod.rs"]
mod common;

use common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::{AdaLNZero, Forward, RoPE2d};
use folo_world::{
    AdaGnResBlock, DiTBlock, LatentEpisodeCache, SampleConfig, SpatialCodec, WorldModel, WorldTrainConfig,
    WorldTrainer, WorldVae, WorldVaeConfig,
};

#[test]
fn color_and_motion_feedback_gpu_parity_plans_and_nan_isolation() {
    let Some(dev) = gpu() else { return };
    let (_guard, base, mut rng) = (no_grad(), SampleConfig::default(), Rng::seed(8001));
    for &dt in gpu_dtypes(dev) {
        let tol = if dt == DType::F16 { 1.3e-4 } else { 2e-6 };
        for (h, w) in [(1, 1), (1, 23), (19, 1), (17, 19), (33, 35)] {
            let raw = Tensor::randn([3, 3, h, w], 0., 0.05, &mut rng).to_dtype(dt).unwrap();
            let ctx = Tensor::randn([3, 9, h, w], 0., 0.04, &mut rng).to_dtype(dt).unwrap();
            for cfg in [base.with_color_feedback(true), base.with_motion_feedback(true)] {
                let sample = |device| {
                    let (r, h) = (
                        to_dev(&raw, device).narrow(0, 1, 2).unwrap(),
                        to_dev(&ctx, device).narrow(0, 1, 2).unwrap(),
                    );
                    let (frame, unclamped) = cfg.finish_frame(r.clone(), &h, true).unwrap();
                    assert!((frame.dtype(), frame.device()) == (dt, device));
                    assert_close(&unclamped, &r, 0., 0., "raw endpoint");
                    frame
                };
                assert_close(&sample(dev), &sample(Device::Cpu), tol, 0., "local RGB feedback");
            }
        }
        // NaN proposal isolation in motion feedback.
        let mut values = [0.02f32; 75];
        values[12] = f32::NAN;
        let raw = t_f32(&values, [1, 3, 5, 5]).to_dtype(dt).unwrap();
        let ctx = Tensor::full([1, 6, 5, 5], 0.04).to_dtype(dt).unwrap();
        let mf = base.with_motion_feedback(true);
        let eval =
            |device| f32s(&mf.finish_frame(to_dev(&raw, device), &to_dev(&ctx, device), true).unwrap().0);
        let (want, got, initial) = (eval(Device::Cpu), eval(dev), f32s(&raw));
        assert!(want[11] == initial[11] && want[0] != initial[0]);
        let ntol = if dt == DType::F16 { 6.2e-5 } else { 2e-6 };
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            if i == 12 {
                assert!(a.is_nan() && b.is_nan());
            } else {
                assert_close_f32(a, b, ntol, 0.0, "nan iso");
            }
        }
    }

    // Plans separate feedback modes and replay latest context (F32 & F16).
    for (dt, history) in [(DType::F32, 1usize), (DType::F16, 2)] {
        if dt == DType::F16 && !folo_core::backend::computes_f16(dev) {
            continue;
        }
        let model = prep_gpu(flow_raw(tiny_cfg(32, history, 5), 72), dev, dt, true);
        let bcfg = euler(1).with_context_noise_level(0.5).with_deterministic_init(true);
        let mut engine = rollout_e(model, bcfg, 88);
        let (mut changed, tol) = ([false; 2], if dt == DType::F16 { 6.2e-5 } else { 2e-6 });
        let options = [bcfg.with_color_feedback(true), bcfg.with_motion_feedback(true)];
        for v in [0.02, -0.03, 0.015, -0.04] {
            let last = Tensor::full([1, 3, 32, 32], v).to_dtype(dt).unwrap();
            let ctx = if history == 1 {
                last.clone()
            } else {
                Tensor::cat(&[Tensor::full([1, 3, 32, 32], -1.5 * v).to_dtype(dt).unwrap(), last.clone()], 1)
                    .unwrap()
            };
            for (i, cfg) in [options[0], bcfg, options[1]].into_iter().enumerate() {
                engine.reset_tensor(ctx.clone(), Some(88)).unwrap();
                let step = engine.step_with_config(&Action::Discrete(1), &cfg).unwrap();
                let raw = step.raw_latent.to_device(Device::Cpu).unwrap();
                assert_close(
                    &raw,
                    &last.to_dtype(DType::F32).unwrap().mul_scalar(0.5).unwrap(),
                    tol,
                    0.,
                    "raw",
                );
                let expected = cfg
                    .finish_frame(raw.to_dtype(DType::F32).unwrap(), &ctx.to_dtype(DType::F32).unwrap(), true)
                    .unwrap()
                    .0
                    .to_dtype(dt)
                    .unwrap();
                assert_close(&step.frame, &expected, tol, 0., "replayed color");
                assert_close(
                    &engine.state().context.narrow(1, (history - 1) * 3, 3).unwrap(),
                    &expected,
                    tol,
                    0.,
                    "next obs",
                );
                if i != 1 {
                    changed[i / 2] |= f32s(&raw.to_dtype(DType::F32).unwrap().clamp(-1., 1.).unwrap())
                        .iter()
                        .zip(f32s(&expected))
                        .any(|(a, b)| (a - b).abs() > 1e-4);
                }
            }
        }
        assert!(changed == [true; 2] && engine.plan_replays() == 6);
    }
}

#[test]
fn gpu_flow_parity_plans_amp_nan_skip_and_latent_cache() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2026);
    let cpu_model = flow_raw(tiny_cfg(32, 2, 5).with_reward_done(true), 10);
    perturb_layers(&cpu_model, 2026, 0.1, &["out_conv.", "film.proj."]);
    let gpu_model = clone_flow_model(&cpu_model, dev);
    assert_gpu_world_model_parity(
        &cpu_model,
        &gpu_model,
        dev,
        32,
        None,
        &t_u32(&[1, 4], [2]),
        2e-3,
        5e-3,
        &mut rng,
    );

    let mut ge = assert_rollout_gpu_parity(cpu_model, gpu_model, 32, 555, &mut rng);
    let before = ge.plan_replays();
    ge.set_sample_config(euler(3)).unwrap();
    for a in disc_acts(&[1, 2, 3, 0]) {
        ge.step(&a).unwrap();
    }
    assert!(ge.plan_replays() > before);

    // GPU AMP training + non-finite batch skipping (with & without AMP / grad_clip).
    let ds = arena_ds(1, 8, 32, 19);
    let sum = WorldTrainer::new(
        WorldTrainConfig { lr0: 1e-3, amp: true, device: dev, ..tiny_train_cfg(32, 2, 9, 1) },
        ds.clone(),
        None,
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(sum.epochs_completed == 1 && sum.final_train_loss.total.is_finite() && sum.steps_completed >= 1);
    let batch = seq_loader(ds.clone(), 2, 2, [32, 32]).epoch(0).next().unwrap().unwrap();
    let mut poisoned = batch.clone();
    poisoned.frames[0] = f32::NAN;
    for (amp, grad_clip) in [(false, 1.0), (true, 1.0), (false, 0.0), (true, 0.0)] {
        let mut tr = WorldTrainer::new(
            WorldTrainConfig { lr0: 1e-3, amp, grad_clip, device: dev, ..tiny_train_cfg(32, 2, 9, 1) },
            ds.clone(),
            None,
        )
        .unwrap();
        let state = |t: &WorldTrainer| (state_bits(t.model()), state_bits(t.ema_model().unwrap()));
        let before = state(&tr);
        assert!(!tr.step_batch(&poisoned).unwrap().total.is_finite());
        assert!(state(&tr) == before && tr.step_count() == 0);
        for step in 1..=2 {
            assert!(tr.step_batch(&batch).unwrap().total.is_finite() && tr.step_count() == step);
            assert_eq!(state(&tr).0 == before.0, step == 1);
        }
    }

    // Custom recurrent model guided ForwardPlans replay parity.
    let rcfg = tiny_cfg(32, 2, 5).with_memory_channels(8).with_reward_done(true);
    let run_rec = |planned: bool| {
        let mut engine =
            rollout_e(FullForward(make_flow(rcfg.clone(), 61, dev)), euler(2).with_cfg_scale(1.5), 7);
        engine.set_plans_enabled(planned);
        engine.reset_frames(&[synth_image(32, 32, 3), synth_image(32, 32, 4)], None).unwrap();
        let steps: Vec<_> = (0..6)
            .map(|i| {
                let s = engine.step(&Action::Discrete(i % 5)).unwrap();
                (bits(&s.raw_latent), bits(engine.state().memory.as_ref().unwrap()))
            })
            .collect();
        if planned {
            assert!(engine.plan_replays() >= 3 && engine.plan_refusal().is_none());
        }
        steps
    };
    assert_eq!(run_rec(true), run_rec(false));

    // GPU LatentEpisodeCache matches per-batch encoding.
    let _g = no_grad();
    let vae = prep_gpu(tiny_vae_eval(4, 4, 0.5, 10), dev, DType::F32, true);
    let ds3 = arena_ds(3, 10, 32, 7);
    let cache = LatentEpisodeCache::build_with_flip(&*ds3, &vae, [32, 32], 4, true).unwrap();
    for (ep, episode) in ds3.episodes.iter().enumerate() {
        let cached = cache.episode(ep).unwrap();
        let (frames, elems) = (episode.frames.len(), cache.frame_elems());
        for start in (0..frames).step_by(4) {
            let end = (start + 4).min(frames);
            for (flip, buf) in [(false, &cached.latents), (true, cached.latents_flipped.as_ref().unwrap())] {
                assert_eq!(
                    buf[start * elems..end * elems],
                    f32s(
                        &vae.encode(&images_to_rgb01_tensor(&episode.frames[start..end], flip, dev)).unwrap()
                    )
                );
            }
        }
    }
}

#[test]
fn gpu_fused_adagn_resblock_and_world_vae_match_unfused_reference() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    for &dt in gpu_dtypes(dev) {
        let (atol, gatol) = if dt == DType::F16 { (3e-2, 6e-2) } else { (2e-3, 4e-3) };
        let blk = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(71)).unwrap();
        perturb_layers(&blk, 2027, 0.2, &["film.proj."]);
        let blk_ref = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(72)).unwrap();
        copy_module_tensors(&blk_ref, &blk);
        let blk = prep_gpu(blk, dev, dt, false);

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
        assert_close(&yg, &y_ref, atol, atol, &format!("adagn fwd {dt}"));
        let gg = yg.backward_with(&gog).unwrap();
        assert_close(gg.get(&xg).unwrap(), g_ref.get(&xc).unwrap(), gatol, gatol, &format!("adagn dx {dt}"));
        assert_close(gg.get(&cg).unwrap(), g_ref.get(&cc).unwrap(), gatol, gatol, &format!("adagn dc {dt}"));
        assert_param_grads_close(&blk_ref, &blk, &g_ref, &gg, gatol, true, &format!("adagn {dt}"));

        // WorldVae GPU-vs-CPU forward + backward parity.
        let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8);
        let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(81)).unwrap();
        let gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(82)).unwrap();
        copy_module_tensors(&gpu_vae, &cpu_vae);
        let gpu_vae = prep_gpu(gpu_vae, dev, dt, false);
        let img_c = Tensor::rand_uniform([2, 3, 16, 16], 0.0, 1.0, &mut rng).requires_grad_();
        let (mu_c, lv_c) = cpu_vae.encode_dist(&img_c).unwrap();
        let dec_c = cpu_vae.decode_unscaled(&mu_c).unwrap();
        let g_c = sq_mean_sum(&[&dec_c, &lv_c]).backward().unwrap();
        let img_g = to_gpu_dt(&img_c, dev, dt, true);
        let (mu_g, lv_g) = gpu_vae.encode_dist(&img_g).unwrap();
        let dec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
        assert_close(&mu_g, &mu_c, atol, atol, &format!("vae mu {dt}"));
        assert_close(&dec_g, &dec_c, atol, atol, &format!("vae dec {dt}"));
        let g_g = sq_mean_sum(&[&dec_g, &lv_g]).backward().unwrap();
        assert_close(
            g_g.get(&img_g).unwrap(),
            g_c.get(&img_c).unwrap(),
            gatol,
            gatol,
            &format!("vae dimg {dt}"),
        );
        assert_param_grads_close(&cpu_vae, &gpu_vae, &g_c, &g_g, gatol, true, &format!("vae {dt}"));
    }
}

#[test]
fn gpu_fused_dit_block_and_world_model_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let (mut rng, has_f16) = (Rng::seed(2028), folo_core::backend::computes_f16(dev));

    for &dt in gpu_dtypes(dev) {
        let (atol, gatol) = if dt == DType::F16 { (3e-2, 6e-2) } else { (2e-3, 3e-3) };
        let blk = DiTBlock::new(32, 32, 4, 64, &mut Rng::seed(91)).unwrap();
        perturb_layers(&blk, 2028, 0.2, &["adaln.proj."]);
        let blk_ref = DiTBlock::new(32, 32, 4, 64, &mut Rng::seed(92)).unwrap();
        copy_module_tensors(&blk_ref, &blk);
        let (rope_c, rope_g) =
            (RoPE2d::new(8, 8, 8).unwrap(), prep_gpu(RoPE2d::new(8, 8, 8).unwrap(), dev, dt, false));
        let blk = prep_gpu(blk, dev, dt, false);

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

    // Full DiTWorldModel GPU-vs-CPU parity (F32, F16, AMP) + fused kernel dispatch trace + plan replay.
    let dcfg = tiny_dit_cfg(16, 2, 5).with_reward_done(true);
    let depth = dcfg.depth;
    let cpu_dit = dit_raw(dcfg.clone(), 95);
    perturb_layers(&cpu_dit, 2028, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);
    let (xc, ctxc) = rand_x_ctx(2, 3, 2, 16, 16, 0.5, &mut rng);
    let xc = xc.requires_grad_();
    let (tc, tauc, actc) = (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.3], [2]), t_u32(&[1, 4], [2]));
    let yc = cpu_dit.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let gc = sq_mean_sum(&[&yc.velocity, yc.reward.as_ref().unwrap()]).backward().unwrap();
    for &(dt, amp) in if has_f16 {
        &[(DType::F32, false), (DType::F16, false), (DType::F32, true)][..]
    } else {
        &[(DType::F32, false)][..]
    } {
        let gdit = prep_gpu(clone_dit_model(&cpu_dit, Device::Cpu), dev, dt, false);
        let (xg, ctxg, tg, taug, actg) = gpu_vel_inputs(dev, dt, &xc, &ctxc, &tc, &tauc, &actc, true);
        let yg =
            folo_core::with_autocast(amp, || gdit.predict_velocity(&xg, &ctxg, &tg, &taug, &actg)).unwrap();
        let (atol, gatol) = if dt == DType::F16 || amp { (5e-2, 8e-2) } else { (3e-3, 4e-3) };
        assert_close(&yg.velocity, &yc.velocity, atol, atol, "dit vel");
        assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), atol, atol, "dit rew");
        let gg = sq_mean_sum(&[&yg.velocity, yg.reward.as_ref().unwrap()]).backward().unwrap();
        assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), gatol, gatol, "dit dx");
        assert_param_grads_close(&cpu_dit, &gdit, &gc, &gg, gatol, false, "dit");
    }

    let (pctx, pdev) = private_gpu_ctx(7);
    let trace_dit = prep_gpu(dit_raw(dcfg, 97), pdev, DType::F32, true);
    let (_ng, _fused_reset) = (no_grad(), FusedGuard);
    folo_world::model::set_fused_world_ops_override(Some(true));
    let [xp, ctxp, tp, taup] = trace_inputs(16, pdev, &mut rng);
    let actp = to_dev(&t_u32(&[2], [1]), pdev);
    let (_, ops) =
        trace_op_names(&pctx, || trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap());
    let (adaln_n, res_n) = (
        ops.iter().filter(|&&o| o == "norm_adaln_fwd").count(),
        ops.iter().filter(|&&o| o == "norm_res_fwd").count(),
    );
    if pctx.caps().max_storage_buffers >= 8 {
        assert_eq!((adaln_n, res_n), (1, 2 * depth));
    } else {
        assert_eq!((adaln_n, res_n), (2 * depth + 1, 0));
    }
    assert_eq!(ops.iter().filter(|&&o| o == "swiglu_split_fwd").count(), depth);
    assert!(pctx.kernels_without_registry().is_empty());
    assert_velocity_plan_replay(&trace_dit, [&xp, &ctxp, &tp, &taup, &actp], "dit_plan");
}
