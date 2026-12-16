//! Parity, calibration, edge-case, and GPU `ForwardPlans` replay tests for `sample_next_frame_omni`
//! ODE hoisting, 2×-batched CFG + rescale (zero-std safety), multi-step calibrated `FuturePyramid`
//! (`t <= 0.5`), discrete (`U32`/`I64`, `[B]`/`[B,L]`) & continuous (`[B,d]`/`[B,L,d]`/`[B,L,d+1]`)
//! actions, CPU F32, GPU F32/F16/AMP, and `ForwardPlans` replays.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    OdeSolver, SampleConfig, TimeSchedule, WorldActionConfig, sample_next_frame_from_noise_with_memory,
};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OmniModelConfig, OmniRolloutEngine, OmniScale,
    sample_next_frame_omni,
};

use super::{
    assert_all_finite, assert_bits_eq, assert_close, assert_max_abs, clone_eval_on, disc_acts, gpu,
    gpu_plan_lock, gpu_supports_f16, make_test_image, make_tiny_model, max_and_mean_abs_diff, tensor_max_abs,
    tiny_disc_cfg,
};

fn make_calibrated_model(
    action: WorldActionConfig,
    ctx_len: usize,
    mem_ch: usize,
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, ctx_len, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(mem_ch)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("out_conv.")
                || name.contains("film.proj.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.015, &mut rng)).unwrap();
            }
        }
    }
    model.eval();
    model
}

fn fp_max_diff(a: &FuturePyramid, b: &FuturePyramid) -> f32 {
    [(&a.f3, &b.f3), (&a.f4, &b.f4), (&a.f5, &b.f5)]
        .into_iter()
        .map(|(x, y)| tensor_max_abs(x, y))
        .fold(0.0, f32::max)
}

#[test]
fn ode_hoist_cfg_solvers_actions_zero_std_and_gpu_f32_f16_amp_parity() {
    let disc = make_calibrated_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 2001);
    let cont = make_calibrated_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, 2002);
    let mut rng = Rng::seed(2003);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.35, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0 = Tensor::randn([2, 3, 32, 32], 0.0, 0.45, &mut rng);
    let (mem_d, mem_c) =
        (Tensor::randn([2, 8, 4, 4], 0.0, 0.25, &mut rng), Tensor::randn([2, 4, 4, 4], 0.0, 0.25, &mut rng));
    let act_d = Tensor::from_slice(&[0u32, 2, 1, 3], [2, 2]).unwrap();
    let act_c = Tensor::from_slice(&[0.2f32, -0.4, 0.5, 0.1, -0.3, 0.6, 0.0, -0.2], [2, 2, 2]).unwrap();

    let cases = [
        ("e1", SampleConfig::new(OdeSolver::Euler, 1)),
        ("e3_tau", SampleConfig::new(OdeSolver::Euler, 3).with_context_noise_level(0.15)),
        ("e4_sh10", SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(10.0))),
        ("m2_tau", SampleConfig::new(OdeSolver::Midpoint, 2).with_context_noise_level(0.15)),
        ("e1_cfg", SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5)),
        (
            "e3_cfg_r07",
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_cfg_scale(1.5)
                .with_cfg_rescale(0.7)
                .with_context_noise_level(0.15),
        ),
        ("e2_cfg_r10", SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(1.0)),
        ("m2_cfg_r07", SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7)),
        ("h2_cfg_r07", SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.5).with_cfg_rescale(0.7)),
    ];

    let check = |base: &FoloOmniModel,
                 act: &Tensor,
                 mem: &Tensor,
                 dev: Device,
                 dt: DType,
                 tol: f32,
                 tag: &str,
                 subset: &[(&str, SampleConfig)]| {
        let m = clone_eval_on(base, dev, dt);
        let (ctx_d, z0_d, mem_d) = (
            ctx.to_dtype(dt).unwrap().to_device(dev).unwrap(),
            z0.to_dtype(dt).unwrap().to_device(dev).unwrap(),
            mem.to_dtype(dt).unwrap().to_device(dev).unwrap(),
        );
        let act_d = if act.dtype().is_float() {
            act.to_dtype(dt).unwrap().to_device(dev).unwrap()
        } else {
            act.to_device(dev).unwrap()
        };
        let _ng = no_grad();
        let pctx = m.extract_perception_context(&ctx_d).unwrap();
        for (name, scfg) in subset {
            let got =
                sample_next_frame_omni(&m, &ctx_d, &act_d, &z0_d, Some(&mem_d), Some(&pctx), scfg, true)
                    .unwrap();
            let want =
                sample_next_frame_from_noise_with_memory(&m, &ctx_d, &act_d, &z0_d, Some(&mem_d), scfg)
                    .unwrap();
            let ftol = if dt == DType::F16 {
                tol * 3.0 * (if scfg.uses_cfg() { 2.0 * scfg.cfg_scale - 1.0 } else { 1.0 })
            } else {
                tol
            };
            assert_max_abs(&got.frame, &want.frame, ftol, &format!("{tag} {name} frame"));
            if dt == DType::F16 {
                assert!(max_and_mean_abs_diff(&got.frame, &want.frame).1 < 1e-2, "{tag} {name} mean");
            }
            assert_max_abs(
                got.reward.as_ref().unwrap(),
                want.reward.as_ref().unwrap(),
                ftol,
                &format!("{tag} {name} rew"),
            );
            assert_max_abs(
                got.done_logits.as_ref().unwrap(),
                want.done_logits.as_ref().unwrap(),
                ftol,
                &format!("{tag} {name} done"),
            );
            assert_max_abs(
                got.memory.as_ref().unwrap(),
                want.memory.as_ref().unwrap(),
                ftol,
                &format!("{tag} {name} mem"),
            );
            let fp = got.future_pyramid.as_ref().unwrap();
            assert_eq!(fp.f3.dims()[0], 2);
            assert_all_finite(&fp.f3, "fp.f3");
        }
    };

    // 1. CPU F32: full discrete + continuous + alternative action tensor layouts (I64, 1D, 2D, 3D+flag).
    check(&disc, &act_d, &mem_d, Device::Cpu, DType::F32, 1e-4, "cpu_disc", &cases);
    check(&cont, &act_c, &mem_c, Device::Cpu, DType::F32, 1e-4, "cpu_cont", &[cases[1], cases[5], cases[7]]);
    let scfg_alt = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5).with_cfg_rescale(0.5);
    for act_t in
        [Tensor::from_slice(&[0i64, 2, 1, 3], [2, 2]).unwrap(), Tensor::from_slice(&[2u32, 1], [2]).unwrap()]
    {
        let _ng = no_grad();
        let g =
            sample_next_frame_omni(&disc, &ctx, &act_t, &z0, Some(&mem_d), None, &scfg_alt, true).unwrap();
        let w = sample_next_frame_from_noise_with_memory(&disc, &ctx, &act_t, &z0, Some(&mem_d), &scfg_alt)
            .unwrap();
        assert_close(&g.frame, &w.frame, 1e-4, 1e-4, "disc alt layout");
    }
    for act_t in [
        Tensor::from_slice(&[0.25f32, -0.5, -0.1, 0.8], [2, 2]).unwrap(),
        Tensor::from_slice(&[0.1f32, 0.2, 1.0, -0.3, 0.4, 1.0, 0.5, -0.6, 0.0, 0.7, -0.2, 1.0], [2, 2, 3])
            .unwrap(),
    ] {
        let _ng = no_grad();
        let g =
            sample_next_frame_omni(&cont, &ctx, &act_t, &z0, Some(&mem_c), None, &scfg_alt, true).unwrap();
        let w = sample_next_frame_from_noise_with_memory(&cont, &ctx, &act_t, &z0, Some(&mem_c), &scfg_alt)
            .unwrap();
        assert_close(&g.frame, &w.frame, 1e-4, 1e-4, "cont alt layout");
    }

    // 2. Per-sample [B] (t, tau) autograd still flows cleanly into x_in, in_conv, and time_fc1.
    {
        let tm = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2004);
        tm.train();
        let x_in = z0.detach().requires_grad_();
        let out = tm
            .predict_velocity_omni(
                &x_in,
                &ctx,
                &Tensor::from_slice(&[0.12f32, 0.73], [2]).unwrap(),
                &Tensor::from_slice(&[0.0f32, 0.22], [2]).unwrap(),
                &act_d,
                Some(&mem_d),
                None,
                true,
            )
            .unwrap();
        let grads = out
            .velocity
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&out.future_pyramid.as_ref().unwrap().f3.square().unwrap().mean_all().unwrap())
            .unwrap()
            .backward()
            .unwrap();
        let named = tm.named_parameters();
        for p in [
            &x_in,
            &named.iter().find(|(n, _)| n == "dynamics.in_conv.weight").unwrap().1,
            &named.iter().find(|(n, _)| n == "dynamics.cond_embed.time_fc1.weight").unwrap().1,
        ] {
            let v = grads.get(p).unwrap().to_vec::<f32>().unwrap();
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1e-7));
        }
    }

    // 3. Zero-std constant-velocity cfg_rescale (0.7 & 1.0) on CPU & GPU F32/F16.
    let zero_m =
        FoloOmniModel::new(tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(8), &mut Rng::seed(2050))
            .unwrap();
    zero_m.eval();
    let (z_ctx, z_z0, z_mem) = (
        Tensor::zeros([2, 6, 32, 32]),
        Tensor::full_with([2, 3, 32, 32], 0.5, DType::F32, Device::Cpu).unwrap(),
        Tensor::zeros([2, 8, 4, 4]),
    );
    for r in [0.7f32, 1.0] {
        let sc = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(r);
        let _ng = no_grad();
        let g =
            sample_next_frame_omni(&zero_m, &z_ctx, &act_d, &z_z0, Some(&z_mem), None, &sc, true).unwrap();
        let w = sample_next_frame_from_noise_with_memory(&zero_m, &z_ctx, &act_d, &z_z0, Some(&z_mem), &sc)
            .unwrap();
        assert_all_finite(&g.frame, "zero-std");
        assert_max_abs(&g.frame, &w.frame, 1e-5, "zero-std frame");
    }

    // 4. GPU F32, GPU F16, GPU AMP, and GPU ForwardPlans replays (OmniRolloutEngine & BatchedOmniRolloutEngine).
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check(&disc, &act_d, &mem_d, dev, DType::F32, 5e-4, "gpu_f32_disc", &cases);
    check(&cont, &act_c, &mem_c, dev, DType::F32, 5e-4, "gpu_f32_cont", &[cases[1], cases[5], cases[7]]);
    if gpu_supports_f16(dev) {
        check(
            &disc,
            &act_d,
            &mem_d,
            dev,
            DType::F16,
            1e-2,
            "gpu_f16_disc",
            &[cases[1], cases[2], cases[5], cases[7], cases[8]],
        );
        let gm32 = clone_eval_on(&disc, dev, DType::F32);
        let (cg, zg, mg, ag) = (
            ctx.to_device(dev).unwrap(),
            z0.to_device(dev).unwrap(),
            mem_d.to_device(dev).unwrap(),
            act_d.to_device(dev).unwrap(),
        );
        let _ng = no_grad();
        with_autocast(true, || {
            let pctx = gm32.extract_perception_context(&cg).unwrap();
            for (name, sc) in [&cases[1], &cases[5]] {
                let g =
                    sample_next_frame_omni(&gm32, &cg, &ag, &zg, Some(&mg), Some(&pctx), sc, true).unwrap();
                let w =
                    sample_next_frame_from_noise_with_memory(&gm32, &cg, &ag, &zg, Some(&mg), sc).unwrap();
                assert_max_abs(&g.frame, &w.frame, 3e-2, &format!("gpu_amp {name}"));
            }
        });
    }

    // GPU ForwardPlans replays for single-stream & batched CFG + spatial memory (F32 & F16).
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2030);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 11)];
    let batch_acts = disc_acts(&[0, 1, 2, 3]);
    for (dt_lbl, dt, tol) in [("F32", DType::F32, 5e-4f32), ("F16", DType::F16, 3e-2f32)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let gm = clone_eval_on(&base, dev, dt);
        for scfg in [
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_cfg_scale(1.5)
                .with_cfg_rescale(0.7)
                .with_deterministic_init(true),
            SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5).with_deterministic_init(true),
            SampleConfig::new(OdeSolver::Heun, 2)
                .with_cfg_scale(1.5)
                .with_cfg_rescale(0.3)
                .with_deterministic_init(true),
        ] {
            let mut ep = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 77).unwrap();
            let mut ee = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 77).unwrap();
            ee.set_plans_enabled(false);
            ep.reset_frames(&frames, Some(77)).unwrap();
            ee.reset_frames(&frames, Some(77)).unwrap();
            for step in 0..4 {
                let a = Action::Discrete(step % 4);
                let (sp, se) = (ep.step(&a).unwrap(), ee.step(&a).unwrap());
                assert_close(&sp.frame, &se.frame, tol, tol, &format!("{dt_lbl} single step {step}"));
                assert_close(
                    ep.state().memory.as_ref().unwrap(),
                    ee.state().memory.as_ref().unwrap(),
                    tol,
                    tol,
                    "mem",
                );
            }
            assert_eq!(ep.plan_replays(), 2, "{dt_lbl} refusal={:?}", ep.plan_refusal());
        }
        let bcfg = SampleConfig::new(OdeSolver::Euler, 2)
            .with_cfg_scale(1.5)
            .with_cfg_rescale(0.5)
            .with_deterministic_init(true);
        let mut bp = BatchedOmniRolloutEngine::new(gm.clone_weights().unwrap(), bcfg, 4, 91).unwrap();
        let mut be = BatchedOmniRolloutEngine::new(gm, bcfg, 4, 91).unwrap();
        be.set_plans_enabled(false);
        bp.reset_broadcast(&frames, &[], Some(91)).unwrap();
        be.reset_broadcast(&frames, &[], Some(91)).unwrap();
        for _ in 0..4 {
            let (sp, se) =
                (bp.step_batch_latents(&batch_acts).unwrap(), be.step_batch_latents(&batch_acts).unwrap());
            assert_close(&sp.raw_latents, &se.raw_latents, tol, tol, &format!("{dt_lbl} batched cfg"));
        }
        assert_eq!(bp.plan_replays(), 2, "{dt_lbl} batched refusal={:?}", bp.plan_refusal());
    }
}

// The inference projection changes FP32 reduction order. Keep the oracle in the
// sampler's gradient mode so the calibrated step can still be checked bit for bit.
fn check_calibrated_future_pyramid() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 601);
    let mut rng = Rng::seed(602);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0 = Tensor::randn([1, 3, 32, 32], 0.0, 1.0, &mut rng);
    let act = Tensor::from_vec(vec![1u32, 3], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng);
    let pctx = model.extract_perception_context(&ctx).unwrap();
    let tau = Tensor::zeros([1]);

    let pv = |x: &Tensor, t: f32, emit: bool| {
        model
            .predict_velocity_omni(x, &ctx, &Tensor::full([1], t), &tau, &act, Some(&mem), Some(&pctx), emit)
            .unwrap()
    };

    // 1. Euler(4/8, Uniform/Cosine/Shifted(3.0)) emits FuturePyramid bit-identical to t<=0.5 step, NOT last OOD step.
    for (cfg, target_step, label) in [
        (SampleConfig::new(OdeSolver::Euler, 4), 2usize, "euler4"),
        (SampleConfig::new(OdeSolver::Euler, 8), 4, "euler8"),
        (SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Cosine), 2, "euler4_cos"),
        (SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(3.0)), 1, "euler4_sh3"),
    ] {
        let got_fp = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &cfg, true)
            .unwrap()
            .future_pyramid
            .unwrap();
        let (want_fp, ood_fp) = {
            let (mut x, mut w, mut o) = (z0.clone(), None, None);
            for s in 0..cfg.num_steps {
                let (t0, t1) = (cfg.schedule.t_at(s, cfg.num_steps), cfg.schedule.t_at(s + 1, cfg.num_steps));
                let out = pv(&x, t0, s == target_step || s + 1 == cfg.num_steps);
                if s == target_step {
                    w = out.future_pyramid.clone();
                }
                if s + 1 == cfg.num_steps {
                    o = out.future_pyramid;
                }
                x = x.add(&out.velocity.mul_scalar(t1 - t0).unwrap()).unwrap();
            }
            (w.unwrap(), o.unwrap())
        };
        assert_bits_eq(&got_fp.f3, &want_fp.f3, label);
        assert_bits_eq(&got_fp.f4, &want_fp.f4, label);
        assert_bits_eq(&got_fp.f5, &want_fp.f5, label);
        if label == "euler4" && folo_core::is_grad_enabled() {
            let inferred = folo_core::with_no_grad(|| {
                sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &cfg, true)
                    .unwrap()
                    .future_pyramid
                    .unwrap()
            });
            for (a, b) in [(&got_fp.f3, &inferred.f3), (&got_fp.f4, &inferred.f4), (&got_fp.f5, &inferred.f5)]
            {
                assert_close(a, b, 2e-5, 2e-5, "euler4 grad vs inference");
            }
        }
        assert!(fp_max_diff(&got_fp, &ood_fp) > 1e-4, "{label}: should differ from OOD last step");
    }

    // 2. Midpoint(2) emits at step 1 stage 1 (t=0.5), Heun(4) at step 2 stage 1 (t=0.5), CFG(4) is finite.
    let mp_out = sample_next_frame_omni(
        &model,
        &ctx,
        &act,
        &z0,
        Some(&mem),
        Some(&pctx),
        &SampleConfig::new(OdeSolver::Midpoint, 2),
        true,
    )
    .unwrap();
    let (mp_want, mp_ood) = {
        let o1 = pv(&z0, 0.0, false);
        let o2 = pv(&z0.add(&o1.velocity.mul_scalar(0.25).unwrap()).unwrap(), 0.25, false);
        let x1 = z0.add(&o2.velocity.mul_scalar(0.5).unwrap()).unwrap();
        let o3 = pv(&x1, 0.5, true);
        let o4 = pv(&x1.add(&o3.velocity.mul_scalar(0.25).unwrap()).unwrap(), 0.75, true);
        (o3.future_pyramid.unwrap(), o4.future_pyramid.unwrap())
    };
    assert_bits_eq(&mp_out.future_pyramid.as_ref().unwrap().f3, &mp_want.f3, "midpoint-2");
    assert!(fp_max_diff(mp_out.future_pyramid.as_ref().unwrap(), &mp_ood) > 1e-4);

    let heun_out = sample_next_frame_omni(
        &model,
        &ctx,
        &act,
        &z0,
        Some(&mem),
        Some(&pctx),
        &SampleConfig::new(OdeSolver::Heun, 4),
        true,
    )
    .unwrap();
    let (h_want, h_ood) = {
        let (mut x, mut w, mut o) = (z0.clone(), None, None);
        for s in 0..4usize {
            let (t0, t1) = (s as f32 / 4.0, (s + 1) as f32 / 4.0);
            let o1 = pv(&x, t0, s >= 2);
            if s == 2 {
                w = o1.future_pyramid;
            } else if s == 3 {
                o = o1.future_pyramid;
            }
            let xp = x.add(&o1.velocity.mul_scalar(t1 - t0).unwrap()).unwrap();
            x = if s < 3 {
                let o2 = pv(&xp, t1, false);
                x.add(&o1.velocity.add(&o2.velocity).unwrap().mul_scalar(0.5 * (t1 - t0)).unwrap()).unwrap()
            } else {
                xp
            };
        }
        (w.unwrap(), o.unwrap())
    };
    assert_bits_eq(&heun_out.future_pyramid.as_ref().unwrap().f3, &h_want.f3, "heun-4");
    assert!(fp_max_diff(heun_out.future_pyramid.as_ref().unwrap(), &h_ood) > 1e-4);
    assert_all_finite(
        &sample_next_frame_omni(
            &model,
            &ctx,
            &act,
            &z0,
            Some(&mem),
            Some(&pctx),
            &SampleConfig::new(OdeSolver::Euler, 4).with_cfg_scale(1.7).with_cfg_rescale(0.5),
            true,
        )
        .unwrap()
        .future_pyramid
        .unwrap()
        .f3,
        "cfg4",
    );
}

#[test]
fn multi_step_calibrated_future_pyramid_with_gradients() {
    check_calibrated_future_pyramid();
}

#[test]
fn multi_step_calibrated_future_pyramid_and_gpu_replays() {
    folo_core::with_no_grad(check_calibrated_future_pyramid);

    // 3. GPU ForwardPlans replay for 4-step & 8-step calibrated FuturePyramid.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 7)];
    for num_steps in [4usize, 8] {
        let scfg = SampleConfig::new(OdeSolver::Euler, num_steps);
        let cm = make_tiny_model(
            WorldActionConfig::Discrete { num_actions: 4 },
            2,
            8,
            false,
            630 + num_steps as u64,
        );
        let (mut ce, mut ge) = (
            OmniRolloutEngine::new(cm.clone_weights().unwrap(), scfg, 123).unwrap(),
            OmniRolloutEngine::new(clone_eval_on(&cm, dev, DType::F32), scfg, 123).unwrap(),
        );
        ce.reset_frames(&frames, Some(123)).unwrap();
        ge.reset_frames(&frames, Some(123)).unwrap();
        for a in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(0), Action::Discrete(3)] {
            let (sc, sg) = (ce.step(&a).unwrap(), ge.step(&a).unwrap());
            assert_close(&sg.frame, &sc.frame, 2e-3, 2e-3, "cal frame");
            assert_close(
                &sg.future_pyramid.as_ref().unwrap().f3,
                &sc.future_pyramid.as_ref().unwrap().f3,
                2e-3,
                2e-3,
                "cal f3",
            );
        }
        assert!(ge.plan_replays() >= 2, "euler-{num_steps} refusal={:?}", ge.plan_refusal());
    }
}

#[test]
fn antithetic_endpoints_average_all_pyramid_levels_before_decoding() {
    let _guard = no_grad();
    let model = make_calibrated_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 519);
    let mut rng = Rng::seed(39);
    let ctx = Tensor::randn([1, 6, 32, 32], 0., 0.4, &mut rng).clamp(-1., 1.).unwrap();
    let pctx = model.extract_perception_context(&ctx).unwrap();
    let mem = Tensor::randn([1, 8, 4, 4], 0., 0.3, &mut rng);
    let z = Tensor::randn([1, 3, 32, 32], 0., 1., &mut rng);
    let act = Tensor::from_vec(vec![1u32, 3], [1, 2]).unwrap();
    let run = |start: &Tensor, cfg: &SampleConfig, emit: bool| {
        sample_next_frame_omni(&model, &ctx, &act, start, Some(&mem), Some(&pctx), cfg, emit).unwrap()
    };
    let cfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.7).with_cfg_rescale(0.25);
    let pair = cfg.with_antithetic_mean(true).with_color_feedback(true);
    let a = run(&z, &cfg, true);
    let b = run(&z.mul_scalar(-1.).unwrap(), &cfg, true);
    let m = run(&z, &pair, true);
    let fp1 = a.future_pyramid.unwrap();
    let fp2 = b.future_pyramid.unwrap();
    let fp = m.future_pyramid.unwrap();
    let expected = pair
        .finish_frame(a.raw_frame.add(&b.raw_frame).unwrap().mul_scalar(0.5).unwrap(), &ctx, true)
        .unwrap()
        .0;
    assert_bits_eq(&m.frame, &expected, "single feedback");
    assert!(tensor_max_abs(&fp1.f3, &fp2.f3) > 1e-6);
    for (x, y, z, name) in [
        (a.raw_frame, b.raw_frame, m.raw_frame, "raw"),
        (a.reward.unwrap(), b.reward.unwrap(), m.reward.unwrap(), "reward"),
        (a.done_logits.unwrap(), b.done_logits.unwrap(), m.done_logits.unwrap(), "done"),
        (a.memory.unwrap(), b.memory.unwrap(), m.memory.unwrap(), "memory"),
        (fp1.f3, fp2.f3, fp.f3, "future 3"),
        (fp1.f4, fp2.f4, fp.f4, "future 4"),
        (fp1.f5, fp2.f5, fp.f5, "future 5"),
    ] {
        assert_close(&z, &x.add(&y).unwrap().mul_scalar(0.5).unwrap(), 1e-6, 1e-6, name);
    }
    let off = run(&z, &pair, false);
    assert!(off.future_pyramid.is_none());
    assert_bits_eq(&off.frame, &m.frame, "omitting future features");
}

#[test]
fn antithetic_omni_plan_changes_on_the_same_engine() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _guard = no_grad();
    let base = SampleConfig::new(OdeSolver::Euler, 1);
    let model = make_calibrated_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 533);
    let frames = [make_test_image(32, 32, 11), make_test_image(32, 32, 17)];
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let build = || OmniRolloutEngine::new(clone_eval_on(&model, dev, dt), base, 821).unwrap();
        let (mut planned, mut eager) = (build(), build());
        eager.set_plans_enabled(false);
        planned.reset_frames(&frames, Some(821)).unwrap();
        eager.reset_frames(&frames, Some(821)).unwrap();
        let tol = if dt == DType::F32 { 2e-4 } else { 5e-3 };
        for toggle in [false, true] {
            let cfg = base.with_antithetic_mean(toggle);
            planned.set_sample_config(cfg).unwrap();
            eager.set_sample_config(cfg).unwrap();
            let start = planned.plan_replays();
            for action in [1, 0, 2] {
                let a = Action::Discrete(action);
                let got = planned.step(&a).unwrap();
                let want = eager.step(&a).unwrap();
                assert_close(&got.frame, &want.frame, tol, tol, "paired forecast");
                assert_close(
                    &got.future_pyramid.unwrap().f3,
                    &want.future_pyramid.unwrap().f3,
                    tol,
                    tol,
                    "paired future features",
                );
            }
            assert_eq!(planned.plan_replays(), start + 1, "{:?}", planned.plan_refusal());
        }
    }
}

// Exercise both the eager and recorded one-step prior. The RNG counter is
// advanced once after the null-action forecast has been saved.
fn check_temporal_pair(dev: Device, solver: OdeSolver) {
    use folo_omni::TemporalDetectEngine;
    use folo_vision::{model::v2::DEFAULT_IOU_FUSION_ALPHA, nms::NmsConfig};

    let _guard = no_grad();
    let base = SampleConfig::new(solver, 1);
    let pair = base.with_antithetic_mean(true);
    let model = make_calibrated_model(WorldActionConfig::Discrete { num_actions: 4 }, 1, 8, 403);
    let mut td = TemporalDetectEngine::with_sample_config(
        clone_eval_on(&model, dev, DType::F32),
        pair,
        NmsConfig::default(),
        DEFAULT_IOU_FUSION_ALPHA,
    )
    .unwrap();
    let frame = |i| make_test_image(32, 32, i);
    td.reset(&frame(3), 18).unwrap();
    let null = Tensor::from_vec(vec![4u32], [1]).unwrap().to_device(dev).unwrap();
    for i in [5, 7, 11] {
        let s = td.rollout_state();
        let mut rng = Rng::seed(folo_data::mix_seed(&[s.seed, s.philox_counter - 1, 0x5445_4D50]));
        let z = Tensor::randn_on([1, 3, 32, 32], 0., 1., DType::F32, dev, &mut rng).unwrap();
        let run = |cfg| {
            sample_next_frame_omni(td.model(), &s.context, &null, &z, s.memory.as_ref(), None, cfg, true)
                .unwrap()
        };
        let paired = run(&pair);
        let expect = paired.future_pyramid.unwrap();
        let single = run(&base).future_pyramid.unwrap();
        assert!(fp_max_diff(&expect, &single) > 1e-4);
        let diff = fp_max_diff(s.last_future.as_ref().unwrap(), &expect);
        assert!(diff < 1e-4, "temporal {solver:?} prior error: {diff}");
        td.detect_next(&frame(i), None).unwrap();
        assert_close(
            td.rollout_state().memory.as_ref().unwrap(),
            paired.memory.as_ref().unwrap(),
            1e-5,
            1e-5,
            "carried null memory",
        );
    }
    if !dev.is_cpu() {
        assert!(td.dynamics_plan_replays() > 0, "{:?}", td.dynamics_plan_refusal());
    }
}

#[test]
fn one_step_temporal_priors_use_both_trajectories() {
    for solver in [OdeSolver::Euler, OdeSolver::Heun] {
        check_temporal_pair(Device::Cpu, solver);
    }
}

#[test]
fn one_step_temporal_priors_replay_both_trajectories_on_gpu() {
    let _gpu_guard = gpu_plan_lock();
    if let Some(dev) = gpu() {
        check_temporal_pair(dev, OdeSolver::Euler);
    }
}
