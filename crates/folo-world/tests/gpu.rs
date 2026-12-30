//! GPU parity, AMP training step, fused block traces, and `ForwardPlans::run_many` ODE replay tests.

#[path = "common/mod.rs"]
mod common;

use common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::{AdaLNZero, Forward, Module, RoPE2d};
use folo_world::{
    AdaGnResBlock, DiTBlock, FlowWorldModel, LatentEpisodeCache, OdeSolver, Result, SampleConfig,
    SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig,
};

#[test]
fn color_feedback_gpu_matches_cpu_for_offsets_batches_and_both_storage_types() {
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
                    assert_eq!((frame.dtype(), frame.device()), (dt, device));
                    assert_close(&unclamped, &r, 0., 0., "raw endpoint");
                    frame
                };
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
    let model = prep_gpu(flow_raw(tiny_cfg(32, history, 5), 72), dev, dt, true);
    let base =
        SampleConfig::new(OdeSolver::Euler, 1).with_context_noise_level(0.5).with_deterministic_init(true);
    let mut engine = rollout_e(model, base, 88);
    let (mut changed, tol) = ([false; 2], if dt == DType::F16 { 6.2e-5 } else { 2e-6 });
    let options = [base.with_color_feedback(true), base.with_motion_feedback(true)];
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
            assert_close(
                &engine.state().context.narrow(1, (history - 1) * 3, 3).unwrap(),
                &expected,
                tol,
                0.,
                "next observation",
            );
            if i != 1 {
                changed[i / 2] |= f32s(&raw.to_dtype(DType::F32).unwrap().clamp(-1., 1.).unwrap())
                    .iter()
                    .zip(f32s(&expected))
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
    for &dt in gpu_dtypes(dev) {
        let raw = t_f32(&values, [1, 3, 5, 5]).to_dtype(dt).unwrap();
        let ctx = Tensor::full([1, 6, 5, 5], 0.04).to_dtype(dt).unwrap();
        let eval =
            |device| f32s(&base.finish_frame(to_dev(&raw, device), &to_dev(&ctx, device), true).unwrap().0);
        let (want, got, initial) = (eval(Device::Cpu), eval(dev), f32s(&raw));
        assert_eq!(want[11], initial[11], "adjacent pixel keeps proposal");
        assert_ne!(want[0], initial[0], "a distant correction remains active");
        let tol = if dt == DType::F16 { 6.2e-5 } else { 2e-6 };
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            if i == 12 {
                assert!(a.is_nan() && b.is_nan());
            } else {
                assert_close_f32(a, b, tol, 0.0, &format!("{dt:?}[{i}]"));
            }
        }
    }
}

#[test]
fn gpu_flow_world_model_parity_amp_train_and_forward_plans() {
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
    ge.set_sample_config(SampleConfig::new(OdeSolver::Euler, 3)).unwrap();
    for a in disc_acts(&[1, 2, 3, 0]) {
        ge.step(&a).unwrap();
    }
    assert!(ge.plan_replays() > before);

    let mut eng_l1 = rollout_e(
        prep_gpu(flow_raw(tiny_cfg(32, 1, 4), 29), dev, DType::F32, false),
        SampleConfig::new(OdeSolver::Euler, 1),
        99,
    );
    eng_l1.reset_tensor(Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng), Some(99)).unwrap();
    for _ in 0..4 {
        eng_l1.step(&Action::Discrete(2)).unwrap();
    }
    assert!(eng_l1.plan_replays() >= 2);

    let sum = WorldTrainer::new(
        WorldTrainConfig { lr0: 1e-3, amp: true, device: dev, ..tiny_train_cfg(32, 2, 9, 1) },
        arena_ds(1, 8, 32, 19),
        None,
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(sum.epochs_completed == 1 && sum.final_train_loss.total.is_finite() && sum.steps_completed >= 1);
}

/// A recurrent model that hides its native backbone, like a custom one.
struct Custom(FlowWorldModel);

impl Module for Custom {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("inner", &self.0);
    }
}

impl WorldModel for Custom {
    fn config(&self) -> &WorldModelConfig {
        self.0.config()
    }
    fn supports_action_history(&self) -> bool {
        self.0.supports_action_history()
    }
    fn memory_shape(&self, batch: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
        self.0.memory_shape(batch, hw)
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
    ) -> Result<VelocityOutput> {
        self.0.predict_velocity(x, ctx, t, tau, a)
    }
    fn predict_velocity_with_memory(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        self.0.predict_velocity_with_memory(x, ctx, t, tau, a, memory)
    }
}

#[test]
fn gpu_plans_replay_guided_solves_of_a_custom_recurrent_model() {
    let Some(dev) = gpu() else { return };
    let cfg = tiny_cfg(32, 2, 5).with_memory_channels(8).with_reward_done(true);
    let sample = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5);
    let run = |planned: bool| {
        let mut engine = rollout_e(Custom(make_flow(cfg.clone(), 61, dev)), sample, 7);
        engine.set_plans_enabled(planned);
        engine.reset_frames(&[synth_image(32, 32, 3), synth_image(32, 32, 4)], None).unwrap();
        let steps: Vec<_> = (0..6)
            .map(|i| {
                let step = engine.step(&Action::Discrete(i % 5)).unwrap();
                (bits(&step.raw_latent), bits(engine.state().memory.as_ref().unwrap()))
            })
            .collect();
        if planned {
            assert!(
                engine.plan_replays() >= 3 && engine.plan_refusal().is_none(),
                "{:?}",
                engine.plan_refusal()
            );
        }
        steps
    };
    assert!(run(true) == run(false));
}

#[test]
fn gpu_trainer_skips_a_non_finite_batch_and_trains_on_the_next() {
    let Some(dev) = gpu() else { return };
    let ds = arena_ds(1, 8, 32, 19);
    let batch = seq_loader(ds.clone(), 2, 2, [32, 32]).epoch(0).next().unwrap().unwrap();
    let mut poisoned = batch.clone();
    poisoned.frames[0] = f32::NAN;
    for (amp, grad_clip) in [(false, 1.0), (true, 1.0), (false, 0.0), (true, 0.0)] {
        let cfg = WorldTrainConfig { lr0: 1e-3, amp, grad_clip, device: dev, ..tiny_train_cfg(32, 2, 9, 1) };
        let mut trainer = WorldTrainer::new(cfg, ds.clone(), None).unwrap();
        let state = |t: &WorldTrainer| (state_bits(t.model()), state_bits(t.ema_model().unwrap()));
        let before = state(&trainer);
        assert!(!trainer.step_batch(&poisoned).unwrap().total.is_finite());
        assert!(state(&trainer) == before && trainer.step_count() == 0, "amp {amp} clip {grad_clip}");
        // Warmup starts from a learning rate of zero, so the second step is the first to move the weights.
        for step in 1..=2 {
            assert!(trainer.step_batch(&batch).unwrap().total.is_finite());
            assert_eq!(trainer.step_count(), step);
            assert_eq!(state(&trainer).0 == before.0, step == 1, "amp {amp} clip {grad_clip} step {step}");
        }
    }
}

#[test]
fn gpu_latent_cache_matches_encoding_one_batch_at_a_time() {
    let Some(dev) = gpu() else { return };
    let _guard = no_grad();
    let vae = prep_gpu(tiny_vae_eval(4, 4, 0.5, 10), dev, DType::F32, true);
    // More chunks than the readback queue holds, with a short last one in every episode.
    let ds = arena_ds(3, 10, 32, 7);
    let cache = LatentEpisodeCache::build_with_flip(&*ds, &vae, [32, 32], 4, true).unwrap();
    for (ep, episode) in ds.episodes.iter().enumerate() {
        let cached = cache.episode(ep).unwrap();
        let frames = episode.frames.len();
        let elems = cache.frame_elems();
        assert_eq!(cached.latents.len(), frames * elems);
        for start in (0..frames).step_by(4) {
            let end = (start + 4).min(frames);
            let encode = |flip: bool| {
                let mut rgb = Vec::new();
                for frame in &episode.frames[start..end] {
                    for (c, y, x) in
                        (0..3).flat_map(|c| (0..32).flat_map(move |y| (0..32).map(move |x| (c, y, x))))
                    {
                        let x = if flip { 31 - x } else { x };
                        rgb.push(f32::from(frame.data[(y * 32 + x) * 3 + c]) * (1.0 / 255.0));
                    }
                }
                let rgb = Tensor::from_vec(rgb, [end - start, 3, 32, 32]).unwrap();
                f32s(&vae.encode(&rgb.to_device(dev).unwrap()).unwrap())
            };
            for (flip, cached) in [(false, &cached.latents), (true, cached.latents_flipped.as_ref().unwrap())]
            {
                assert_eq!(
                    cached[start * elems..end * elems],
                    encode(flip),
                    "episode {ep} from {start}, flip {flip}"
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
        assert_eq!(yg.dtype(), dt);
        assert_close(&yg, &y_ref, atol, atol, &format!("adagn fwd {dt}"));
        let gg = yg.backward_with(&gog).unwrap();
        assert_close(gg.get(&xg).unwrap(), g_ref.get(&xc).unwrap(), gatol, gatol, &format!("adagn dx {dt}"));
        assert_close(gg.get(&cg).unwrap(), g_ref.get(&cc).unwrap(), gatol, gatol, &format!("adagn dc {dt}"));
        assert_param_grads_close(&blk_ref, &blk, &g_ref, &gg, gatol, true, &format!("adagn {dt}"));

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
        assert_eq!(
            gpu_vae.decode(&gpu_vae.encode(&img_g.detach()).unwrap()).unwrap().dims(),
            &[2, 3, 16, 16]
        );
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
        let (yg, gg) = {
            let yg = blk.forward(&xg, &cg, &rope_g, 4, 4).unwrap();
            assert_eq!(yg.dtype(), dt);
            assert_close(&yg, &y_ref, atol, atol, &format!("dit_blk fwd {dt}"));
            let gg = yg.backward_with(&gog).unwrap();
            (yg, gg)
        };
        let _ = yg;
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

    let dcfg = tiny_dit_cfg(16, 2, 5).with_reward_done(true);
    let depth = dcfg.depth;
    let cpu_dit = dit_raw(dcfg.clone(), 95);
    perturb_layers(&cpu_dit, 2028, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);

    let (xc, ctxc) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (tc, tauc, actc) = (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.3], [2]), t_u32(&[1, 4], [2]));
    let yc = cpu_dit.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let gc = sq_mean_sum(&[&yc.velocity, yc.reward.as_ref().unwrap()]).backward().unwrap();

    for &(dt, amp) in if has_f16 {
        &[(DType::F32, false), (DType::F16, false), (DType::F32, true)][..]
    } else {
        &[(DType::F32, false)][..]
    } {
        let gdit = prep_gpu(clone_dit_model(&cpu_dit, Device::Cpu), dev, dt, false);
        let (xg, ctxg, tg, taug, actg) = (
            to_gpu_dt(&xc, dev, dt, true),
            to_gpu_dt(&ctxc, dev, dt, false),
            to_gpu_dt(&tc, dev, dt, false),
            to_gpu_dt(&tauc, dev, dt, false),
            to_dev(&actc, dev),
        );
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
    let _ng = no_grad();
    struct FusedReset;
    impl Drop for FusedReset {
        fn drop(&mut self) {
            folo_world::model::set_fused_world_ops_override(None);
        }
    }
    let _fused_reset = FusedReset;
    folo_world::model::set_fused_world_ops_override(Some(true));
    let [xp, ctxp, tp, taup] = trace_inputs(16, pdev, &mut rng);
    let actp = to_dev(&t_u32(&[2], [1]), pdev);
    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let ops = pctx.trace_end();
    let adaln_n = ops.iter().filter(|o| o.name == "norm_adaln_fwd").count();
    let res_adaln_n = ops.iter().filter(|o| o.name == "norm_res_fwd").count();
    if pctx.caps().max_storage_buffers >= 8 {
        assert_eq!(adaln_n, 1, "only block 0 norm1 uses standalone norm_adaln_fwd");
        assert_eq!(res_adaln_n, 2 * depth, "subsequent gated-residual + AdaLN steps fuse into norm_res_fwd");
    } else {
        assert_eq!(adaln_n, 2 * depth + 1);
        assert_eq!(res_adaln_n, 0);
    }
    assert_eq!(ops.iter().filter(|o| o.name == "swiglu_split_fwd").count(), depth);
    assert!(pctx.kernels_without_registry().is_empty());
    assert_velocity_plan_replay(&trace_dit, [&xp, &ctxp, &tp, &taup, &actp], "dit_plan");
}
