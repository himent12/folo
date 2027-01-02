//! The two trajectories in a point forecast read identical inputs except for the sign of z.

use super::*;

#[test]
fn antithetic_mean_clamp_grad_check_and_memory_isolation() {
    let base = euler(1);
    let cfg = base.with_antithetic_mean(true);
    assert!(
        !serde_json::to_string(&base).unwrap().contains("antithetic_mean")
            && cfg.with_deterministic_init(true).validate().is_err()
    );
    assert_serde_roundtrip(&cfg);

    let model =
        FnWorldModel::new(tiny_cfg(8, 1, 3), |x, _, _, _, _| Ok(vel_only(x.mul(x)?.mul_scalar(0.125)?)));
    let (ctx, z, action) =
        (Tensor::full([1, 3, 8, 8], 0.45), Tensor::full([1, 3, 8, 8], 2.), t_u32(&[0], [1]));
    let run = |noise: &Tensor, c: &SampleConfig| {
        sample_next_frame_from_noise(&model, &ctx, &action, noise, c).unwrap()
    };
    let c = cfg.with_color_feedback(true);
    folo_core::with_no_grad(|| {
        let (out, raw) = (run(&z, &c), Tensor::full([1, 3, 8, 8], 0.5));
        let expected = c.finish_frame(raw.clone(), &ctx, true).unwrap().0;
        assert!(
            bits(&raw) != bits(&expected)
                && (bits(&out.raw_frame), bits(&out.frame)) == (bits(&raw), bits(&expected))
        );
    });
    use folo_core::testing::{GradCheck, grad_check_with};
    grad_check_with(
        |xs| Ok(run(&xs[0], &cfg).raw_frame),
        &[z],
        &GradCheck { max_checks: 3, ..Default::default() },
    )
    .unwrap();

    // Antithetic trajectories share only incoming memory (UNet + DiT).
    fn check_indep(m: impl WorldModel, act: Tensor) {
        let (_g, mut rng) = (no_grad(), Rng::seed(2591));
        randomize_zero_init_layers(&m, 312, 0.025);
        let (ctx, z) =
            (Tensor::randn([2, 6, 8, 8], 0., 0.35, &mut rng), Tensor::randn([2, 3, 8, 8], 0., 1., &mut rng));
        let mem = Tensor::randn(m.memory_shape(2, [8, 8]).unwrap(), 0., 0.15, &mut rng);
        let before = bits(&mem);
        let eval = |s: &Tensor, sc: &SampleConfig| {
            folo_world::sample_next_frame_from_noise_with_memory(&m, &ctx, &act, s, Some(&mem), sc).unwrap()
        };
        for sc in [
            euler(1),
            SampleConfig::new(OdeSolver::Heun, 2)
                .with_cfg_scale(1.6)
                .with_cfg_rescale(0.3)
                .with_schedule(folo_world::TimeSchedule::Cosine),
        ] {
            let (a, b, pair) = (
                eval(&z, &sc),
                eval(&z.mul_scalar(-1.).unwrap(), &sc),
                eval(&z, &sc.with_antithetic_mean(true)),
            );
            for (x, y, got, name) in [
                (a.raw_frame, b.raw_frame, pair.raw_frame, "endpoint"),
                (a.memory.unwrap(), b.memory.unwrap(), pair.memory.unwrap(), "memory"),
                (a.reward.unwrap(), b.reward.unwrap(), pair.reward.unwrap(), "reward"),
                (a.done_logits.unwrap(), b.done_logits.unwrap(), pair.done_logits.unwrap(), "done"),
            ] {
                assert_close(&got, &x.add(&y).unwrap().mul_scalar(0.5).unwrap(), 1e-6, 1e-6, name);
            }
            assert_eq!(before, bits(&mem));
        }
    }
    check_indep(
        flow_raw(tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true), 377),
        t_u32(&[2, 3, 1, 4], [2, 2]),
    );
    check_indep(
        dit_raw(tiny_dit_cont_cfg(8, 2, 2).with_memory_channels(4).with_reward_done(true), 17),
        Tensor::randn([2, 2, 2], 0., 0.45, &mut Rng::seed(55)),
    );
}

#[test]
fn antithetic_gpu_plan_midpoint_and_reused_memory_buffer() {
    // Reused memory buffer across all solvers.
    {
        let (_g, mut rng) = (no_grad(), Rng::seed(2603));
        let (ctx, action) = (Tensor::zeros([2, 3, 8, 8]), t_u32(&[1, 2], [2]));
        let noise: [Tensor; 2] = std::array::from_fn(|_| Tensor::randn([2, 3, 8, 8], 0., 1., &mut rng));
        let run = |reuse: bool, cfg: &SampleConfig| {
            let buffer = reuse.then(|| Tensor::zeros([2, 1, 8, 8]));
            let model = FnMemWorldModel::new(tiny_cfg(8, 1, 3), move |x, _, t, _, action, memory| {
                let sc = |v: &Tensor| v.to_dtype(DType::F32)?.reshape([x.dims()[0], 1, 1, 1]);
                let next = memory
                    .unwrap()
                    .mul_scalar(0.5)?
                    .add(&x.narrow(1, 0, 1)?.mul_scalar(0.25)?)?
                    .add(&sc(action)?.add(&sc(t)?)?)?;
                let velocity = next.broadcast_to(x.dims())?.mul_scalar(0.75)?;
                let memory_out = match &buffer {
                    Some(buf) => {
                        buf.copy_from(&next)?;
                        buf.clone()
                    }
                    None => next,
                };
                Ok(VelocityOutput { velocity, reward: None, done_logits: None, memory_out: Some(memory_out) })
            })
            .with_mem_shape(|b, [h, w]| [b, 1, h, w]);
            let mut mem = Tensor::full([2, 1, 8, 8], 0.3);
            noise.each_ref().map(|z| {
                let out = folo_world::sample_next_frame_from_noise_with_memory(
                    &model,
                    &ctx,
                    &action,
                    z,
                    Some(&mem),
                    cfg,
                )
                .unwrap();
                mem = out.memory.unwrap();
                (bits(&out.raw_frame), bits(&mem))
            })
        };
        for solver in [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun, OdeSolver::UniPc2] {
            let base = SampleConfig::new(solver, 3).with_cfg_scale(1.5);
            for cfg in [base, base.with_antithetic_mean(true)] {
                assert_eq!(run(true, &cfg), run(false, &cfg), "{cfg:?}");
            }
        }
    }

    let Some(dev) = gpu() else { return };
    let _g = no_grad();
    let model = flow_raw(tiny_cfg(16, 2, 4).with_memory_channels(8).with_reward_done(true), 53);
    randomize_zero_init_layers(&model, 723, 0.04);
    let base = euler(1);
    let (mut planned, mut eager) = (
        rollout_e(clone_flow_model(&model, dev), base, 991),
        rollout_e(clone_flow_model(&model, dev), base, 991),
    );
    eager.set_plans_enabled(false);
    let imgs = synth_images(16, &[5, 13]);
    planned.reset_frames(&imgs, Some(610)).unwrap();
    eager.reset_frames(&imgs, Some(610)).unwrap();
    for use_pair in [false, true] {
        let cfg = base.with_antithetic_mean(use_pair);
        planned.set_sample_config(cfg).unwrap();
        eager.set_sample_config(cfg).unwrap();
        let start = planned.plan_replays();
        for a in disc_acts(&[0, 1, 3]) {
            let (got, want) = (planned.step(&a).unwrap(), eager.step(&a).unwrap());
            assert_close(&got.raw_latent, &want.raw_latent, 5e-5, 5e-5, "planned endpoint");
            assert_close(
                planned.state().memory.as_ref().unwrap(),
                eager.state().memory.as_ref().unwrap(),
                5e-5,
                5e-5,
                "planned memory",
            );
        }
        assert_eq!(planned.plan_replays(), start + 1, "{:?}", planned.plan_refusal());
    }

    const N: usize = 259;
    for dt in [DType::F32, DType::F16] {
        let mut values: Vec<f32> = (0..2 * N + 3).map(|i| (i as f32 - 151.) / 25.).collect();
        let m = if dt == DType::F16 { 65504. } else { f32::MAX };
        values[1..6].copy_from_slice(&[m, m, -m, 0.5 * m, -m]);
        values[N + 2..N + 7].copy_from_slice(&[m, -m, -m, 0.5 * m, 0.3 * m]);
        if dt == DType::F16 {
            let t = 2_f32.powi(-24);
            values[6..10].copy_from_slice(&[t, t, 2. * t, -t]);
            values[N + 7..N + 11].copy_from_slice(&[t, 2. * t, 3. * t, -2. * t]);
        }
        let host = Tensor::from_vec(values, [2 * N + 3]).unwrap().to_dtype(dt).unwrap();
        let x = host.to_device(dev).unwrap();
        let (a, b) = (x.narrow(0, 1, N).unwrap(), x.narrow(0, N + 2, N).unwrap());
        let out = folo_gpu::try_forecast_midpoint(&a, &b).unwrap().unwrap();
        let expected = folo_world::sampler::trajectory_midpoint(
            &host.narrow(0, 1, N).unwrap(),
            &host.narrow(0, N + 2, N).unwrap(),
        )
        .unwrap();
        assert_eq!((out.dtype(), out.device(), bits(&out)), (dt, dev, bits(&expected)));
        folo_core::with_grad(|| assert!(folo_gpu::try_forecast_midpoint(&a, &b).unwrap().is_none()));
        let plans = folo_gpu::ForwardPlans::new();
        let run_p = |input: &Tensor| {
            plans
                .run::<folo_core::Error>(&[], input, &|_| {}, |s| {
                    Ok(vec![
                        folo_gpu::try_forecast_midpoint(&s.narrow(0, 1, N)?, &s.narrow(0, N + 2, N)?)?
                            .unwrap(),
                    ])
                })
                .unwrap()
                .remove(0)
        };
        for _ in 0..3 {
            assert_eq!(bits(&run_p(&x)), bits(&expected));
        }
        let replays = plans.replays();
        let changed = Tensor::full_with([2 * N + 3], 0.75, dt, Device::Cpu).unwrap().to_device(dev).unwrap();
        assert_eq!(bits(&run_p(&changed)), bits(&changed.narrow(0, 0, N).unwrap()));
        assert_eq!(plans.replays(), replays + 1, "{:?}", plans.refusal());
        let strided = a.reshape([7, 37]).unwrap().transpose(0, 1).unwrap();
        assert!(
            folo_gpu::try_forecast_midpoint(&strided, &strided).unwrap().is_none()
                && folo_gpu::try_forecast_midpoint(&a, &b.narrow(0, 0, 1).unwrap()).unwrap().is_none()
                && bits(&folo_world::sampler::trajectory_midpoint(&strided, &strided).unwrap())
                    == bits(&strided)
        );
    }
}
