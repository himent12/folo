//! Parity, calibration, edge-case, and GPU `ForwardPlans` replay tests for `sample_next_frame_omni`
//! ODE hoisting, 2x-batched CFG + rescale, multi-step calibrated `FuturePyramid`, and antithetic pairs.

use folo_world::{TimeSchedule, sample_next_frame_from_noise_with_memory};

use super::*;

#[test]
fn ode_hoist_cfg_solvers_actions_zero_std_and_gpu_f32_f16_amp_parity() {
    let disc = make_calibrated_model(disc_act(4), 2, 8, 2001);
    let cont = make_calibrated_model(cont_act(2), 2, 4, 2002);
    let mut rng = Rng::seed(2003);
    let (ctx, z0) = (randn_clamped([2, 6, 32, 32], 0.35, &mut rng), randn([2, 3, 32, 32], 0.45, &mut rng));
    let (mem_d, mem_c) = (randn([2, 8, 4, 4], 0.25, &mut rng), randn([2, 4, 4, 4], 0.25, &mut rng));
    let (act_d, act_c) =
        (t_u32(&[0, 2, 1, 3], [2, 2]), t_f32(&[0.2, -0.4, 0.5, 0.1, -0.3, 0.6, 0.0, -0.2], [2, 2, 2]));

    let cases = [
        ("e3_tau", SampleConfig::new(OdeSolver::Euler, 3).with_context_noise_level(0.15)),
        ("e4_sh10", SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(10.0))),
        (
            "e3_cfg_r07",
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_cfg_scale(1.5)
                .with_cfg_rescale(0.7)
                .with_context_noise_level(0.15),
        ),
        ("m2_cfg_r07", SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7)),
        ("h2_cfg_r07", SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.5).with_cfg_rescale(0.7)),
    ];
    let pair_sample = |m: &FoloOmniModel,
                       c: &Tensor,
                       a: &Tensor,
                       z: &Tensor,
                       mm: &Tensor,
                       pctx: Option<&OmniPerceptionContext>,
                       sc: &SampleConfig| {
        let _ng = no_grad();
        (
            sample_next_frame_omni(m, c, a, z, Some(mm), pctx, sc, true).unwrap(),
            sample_next_frame_from_noise_with_memory(m, c, a, z, Some(mm), sc).unwrap(),
        )
    };
    let check = |base: &FoloOmniModel,
                 act: &Tensor,
                 mem: &Tensor,
                 dev: Device,
                 dt: DType,
                 tol: f32,
                 tag: &str,
                 subset: &[(&str, SampleConfig)]| {
        let m = clone_eval_on(base, dev, dt);
        let (cd, zd, md, ad) = (
            to_dev_dt(&ctx, dev, dt),
            to_dev_dt(&z0, dev, dt),
            to_dev_dt(mem, dev, dt),
            to_dev_dt(act, dev, dt),
        );
        let pctx = folo_core::with_no_grad(|| m.extract_perception_context(&cd).unwrap());
        for (name, scfg) in subset {
            let (got, want) = pair_sample(&m, &cd, &ad, &zd, &md, Some(&pctx), scfg);
            let ftol = if dt == DType::F16 {
                tol * 3.0 * (if scfg.uses_cfg() { 2.0 * scfg.cfg_scale - 1.0 } else { 1.0 })
            } else {
                tol
            };
            assert_max_abs(&got.frame, &want.frame, ftol, &format!("{tag} {name} frame"));
            assert_max_abs(
                got.memory.as_ref().unwrap(),
                want.memory.as_ref().unwrap(),
                ftol,
                &format!("{tag} {name} mem"),
            );
            assert_all_finite(&got.future_pyramid.as_ref().unwrap().f3, "fp.f3");
        }
    };

    check(&disc, &act_d, &mem_d, Device::Cpu, DType::F32, 1e-4, "cpu_disc", &cases);
    check(&cont, &act_c, &mem_c, Device::Cpu, DType::F32, 1e-4, "cpu_cont", &[cases[0], cases[2], cases[3]]);

    // Zero-std rescale guard + autograd backward check.
    let zero_m = new_model(tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(8), 2050);
    zero_m.eval();
    let sc_z = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(1.0);
    let (gz, wz) = pair_sample(
        &zero_m,
        &Tensor::zeros([2, 6, 32, 32]),
        &act_d,
        &Tensor::full([2, 3, 32, 32], 0.5),
        &Tensor::zeros([2, 8, 4, 4]),
        None,
        &sc_z,
    );
    assert_max_abs(&gz.frame, &wz.frame, 1e-5, "zero-std");

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check(&disc, &act_d, &mem_d, dev, DType::F32, 5e-4, "gpu_f32_disc", &cases);
    check(&cont, &act_c, &mem_c, dev, DType::F32, 5e-4, "gpu_f32_cont", &[cases[0], cases[2], cases[3]]);
    if gpu_supports_f16(dev) {
        check(&disc, &act_d, &mem_d, dev, DType::F16, 1e-2, "gpu_f16", &[cases[0], cases[2], cases[3]]);
        let gm32 = clone_eval_on(&disc, dev, DType::F32);
        let (cg, zg, mg, ag) = (
            to_dev_dt(&ctx, dev, DType::F32),
            to_dev_dt(&z0, dev, DType::F32),
            to_dev_dt(&mem_d, dev, DType::F32),
            to_dev_dt(&act_d, dev, DType::F32),
        );
        let pctx = folo_core::with_no_grad(|| gm32.extract_perception_context(&cg).unwrap());
        folo_core::with_autocast(true, || {
            for (name, sc) in [&cases[0], &cases[2]] {
                let (g, w) = pair_sample(&gm32, &cg, &ag, &zg, &mg, Some(&pctx), sc);
                assert_max_abs(&g.frame, &w.frame, 3e-2, &format!("gpu_amp {name}"));
            }
        });
    }
    let base = make_tiny_model(disc_act(4), 2, 8, false, 2030);
    let frames = test_images(32, 32, &[3, 11]);
    for dt in gpu_dtypes(dev) {
        let tol = if dt == DType::F32 { 5e-4f32 } else { 3e-2 };
        let scfg = SampleConfig::new(OdeSolver::Euler, 3)
            .with_cfg_scale(1.5)
            .with_cfg_rescale(0.7)
            .with_deterministic_init(true);
        let (mut ep, mut ee) = rollout_pair(&base, dev, dt, scfg, 77);
        ep.reset_frames(&frames, Some(77)).unwrap();
        ee.reset_frames(&frames, Some(77)).unwrap();
        for step in 0..4u32 {
            close(
                &ep.step(&Action::Discrete(step % 4)).unwrap().frame,
                &ee.step(&Action::Discrete(step % 4)).unwrap().frame,
                tol,
                "cfg replay",
            );
        }
        assert_eq!(ep.plan_replays(), 2, "refusal={:?}", ep.plan_refusal());
        let bcfg = SampleConfig::new(OdeSolver::Euler, 2)
            .with_cfg_scale(1.5)
            .with_cfg_rescale(0.7)
            .with_deterministic_init(true);
        let (mut bp, mut be) = batched_pair(&base, dev, dt, bcfg, 3, 77);
        bp.reset_broadcast(&frames, &[], Some(77)).unwrap();
        be.reset_broadcast(&frames, &[], Some(77)).unwrap();
        for a in [disc_acts(&[0, 1, 2]), disc_acts(&[2, 3, 0]), disc_acts(&[1, 0, 3]), disc_acts(&[3, 2, 1])]
        {
            close(
                bp.step_batch(&a).unwrap().frames.as_ref().unwrap(),
                be.step_batch(&a).unwrap().frames.as_ref().unwrap(),
                tol,
                "batched cfg replay",
            );
        }
        assert_eq!(bp.plan_replays(), 2, "batched refusal={:?}", bp.plan_refusal());
    }
}

#[test]
fn multi_step_calibrated_future_pyramid_and_antithetic_pairs() {
    // 1. Calibrated t <= 0.5 FuturePyramid capture for Euler-4/8, Cosine, Shifted, Midpoint-2, and Heun-4
    //    under both grad and no_grad, plus 2e-5 grad-vs-no_grad parity.
    let model = make_tiny_model(disc_act(4), 2, 8, false, 601);
    let mut rng = Rng::seed(602);
    let (ctx, z0, act, mem) = (
        randn_clamped([1, 6, 32, 32], 0.5, &mut rng),
        randn([1, 3, 32, 32], 1.0, &mut rng),
        t_u32(&[1, 3], [1, 2]),
        randn([1, 8, 4, 4], 0.3, &mut rng),
    );
    let check_cal = || {
        let (pctx, tau) = (model.extract_perception_context(&ctx).unwrap(), Tensor::zeros([1]));
        let pv = |x: &Tensor, t: f32, emit: bool| {
            vel_step(&model, x, &ctx, &Tensor::full([1], t), &tau, &act, Some(&mem), Some(&pctx), emit)
        };
        let run_fp = |sc: &SampleConfig| {
            sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), sc, true)
                .unwrap()
                .future_pyramid
                .unwrap()
        };
        for (cfg, target_step, label) in [
            (SampleConfig::new(OdeSolver::Euler, 4), 2usize, "euler4"),
            (SampleConfig::new(OdeSolver::Euler, 8), 4, "euler8"),
            (SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Cosine), 2, "euler4_cos"),
            (
                SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(3.0)),
                1,
                "euler4_sh3",
            ),
        ] {
            let got_fp = run_fp(&cfg);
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
            assert_fp_bits_eq(&got_fp, &w.unwrap(), label);
            if label == "euler4" && folo_core::is_grad_enabled() {
                let ng_fp = folo_core::with_no_grad(|| run_fp(&cfg));
                assert_pairs_close(
                    &[
                        (&got_fp.f3, &ng_fp.f3, "e4 f3"),
                        (&got_fp.f4, &ng_fp.f4, "e4 f4"),
                        (&got_fp.f5, &ng_fp.f5, "e4 f5"),
                    ],
                    2e-5,
                    2e-5,
                );
            }
            assert!(fp_max_diff(&got_fp, &o.unwrap()) > 1e-4);
        }

        let mp_fp = run_fp(&SampleConfig::new(OdeSolver::Midpoint, 2));
        let o1 = pv(&z0, 0.0, false);
        let o2 = pv(&z0.add(&o1.velocity.mul_scalar(0.25).unwrap()).unwrap(), 0.25, false);
        let x1 = z0.add(&o2.velocity.mul_scalar(0.5).unwrap()).unwrap();
        let o3 = pv(&x1, 0.5, true);
        let o4 = pv(&x1.add(&o3.velocity.mul_scalar(0.25).unwrap()).unwrap(), 0.75, true);
        assert_bits_eq(&mp_fp.f3, &o3.future_pyramid.unwrap().f3, "midpoint-2");
        assert!(fp_max_diff(&mp_fp, &o4.future_pyramid.unwrap()) > 1e-4);

        let heun_fp = run_fp(&SampleConfig::new(OdeSolver::Heun, 4));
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
        assert_bits_eq(&heun_fp.f3, &w.unwrap().f3, "heun-4");
        assert!(fp_max_diff(&heun_fp, &o.unwrap()) > 1e-4);
        assert_all_finite(
            &run_fp(&SampleConfig::new(OdeSolver::Euler, 4).with_cfg_scale(1.7).with_cfg_rescale(0.5)).f3,
            "cfg4",
        );
    };
    check_cal();
    folo_core::with_no_grad(check_cal);

    // 2. Antithetic endpoints average raw_frame, heads, memory, and all FuturePyramid levels before feedback.
    {
        let _ng = no_grad();
        let cal_m = make_calibrated_model(disc_act(4), 2, 8, 519);
        let cpctx = cal_m.extract_perception_context(&ctx).unwrap();
        let run = |start: &Tensor, cfg: &SampleConfig, emit: bool| {
            sample_next_frame_omni(&cal_m, &ctx, &act, start, Some(&mem), Some(&cpctx), cfg, emit).unwrap()
        };
        let cfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.7).with_cfg_rescale(0.25);
        let pair = cfg.with_antithetic_mean(true).with_color_feedback(true);
        let (a, b, m) =
            (run(&z0, &cfg, true), run(&z0.mul_scalar(-1.0).unwrap(), &cfg, true), run(&z0, &pair, true));
        let (fp1, fp2, fp) =
            (a.future_pyramid.unwrap(), b.future_pyramid.unwrap(), m.future_pyramid.unwrap());
        let expected = pair
            .finish_frame(a.raw_frame.add(&b.raw_frame).unwrap().mul_scalar(0.5).unwrap(), &ctx, true)
            .unwrap()
            .0;
        assert_bits_eq(&m.frame, &expected, "antithetic feedback");
        for (x, y, zt, name) in [
            (a.raw_frame, b.raw_frame, m.raw_frame, "raw"),
            (a.memory.unwrap(), b.memory.unwrap(), m.memory.unwrap(), "mem"),
            (fp1.f3, fp2.f3, fp.f3, "f3"),
            (fp1.f5, fp2.f5, fp.f5, "f5"),
        ] {
            close(&zt, &x.add(&y).unwrap().mul_scalar(0.5).unwrap(), 1e-6, name);
        }
        assert_bits_eq(&run(&z0, &pair, false).frame, &m.frame, "omit future");
    }

    // 3. One-step antithetic temporal priors (CPU + GPU) + GPU antithetic plan toggle.
    let tm = make_calibrated_model(disc_act(4), 1, 8, 403);
    let check_temporal = |device: Device, solver: OdeSolver| {
        let _guard = no_grad();
        let b = SampleConfig::new(solver, 1);
        let pair = b.with_antithetic_mean(true);
        let mut td = td_with_sample(clone_eval_on(&tm, device, DType::F32), pair, &NmsConfig::default());
        td.reset(&make_test_image(32, 32, 3), 18).unwrap();
        let null = t_u32(&[4], [1]).to_device(device).unwrap();
        for i in [5u8, 7, 11] {
            let s = td.rollout_state();
            let mut r = Rng::seed(folo_data::mix_seed(&[s.seed, s.philox_counter - 1, 0x5445_4D50]));
            let z = Tensor::randn_on([1, 3, 32, 32], 0., 1., DType::F32, device, &mut r).unwrap();
            let run = |cfg| {
                sample_next_frame_omni(td.model(), &s.context, &null, &z, s.memory.as_ref(), None, cfg, true)
                    .unwrap()
            };
            let paired = run(&pair);
            let expect = paired.future_pyramid.unwrap();
            assert!(
                fp_max_diff(&expect, &run(&b).future_pyramid.unwrap()) > 1e-4
                    && fp_max_diff(s.last_future.as_ref().unwrap(), &expect) < 1e-4
            );
            td.detect_next(&make_test_image(32, 32, i), None).unwrap();
            close(
                td.rollout_state().memory.as_ref().unwrap(),
                paired.memory.as_ref().unwrap(),
                1e-5,
                "null mem",
            );
        }
        if !device.is_cpu() {
            assert!(td.dynamics_plan_replays() > 0, "{:?}", td.dynamics_plan_refusal());
        }
    };
    check_temporal(Device::Cpu, OdeSolver::Euler);
    check_temporal(Device::Cpu, OdeSolver::Heun);

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_temporal(dev, OdeSolver::Euler);
    let frames = test_images(32, 32, &[3, 7]);
    for num_steps in [4usize, 8] {
        let gm_base = make_tiny_model(disc_act(4), 2, 8, false, 630 + num_steps as u64);
        let mut ce = rollout_reset(clone_w(&gm_base), &frames, num_steps, false, 123);
        let mut ge = rollout_reset(clone_eval_on(&gm_base, dev, DType::F32), &frames, num_steps, false, 123);
        for a in disc_acts(&[1, 2, 0, 3]) {
            let (sc, sg) = (ce.step(&a).unwrap(), ge.step(&a).unwrap());
            pairs_close(
                &[
                    (&sg.frame, &sc.frame, "cal frame"),
                    (&sg.future_pyramid.unwrap().f3, &sc.future_pyramid.unwrap().f3, "cal f3"),
                ],
                2e-3,
            );
        }
        assert!(ge.plan_replays() >= 2, "euler-{num_steps} refusal={:?}", ge.plan_refusal());
    }
    let base = SampleConfig::new(OdeSolver::Euler, 1);
    let cm = make_calibrated_model(disc_act(4), 2, 8, 533);
    for dt in gpu_dtypes(dev) {
        let (mut planned, mut eager) = rollout_pair(&cm, dev, dt, base, 821);
        planned.reset_frames(&frames, Some(821)).unwrap();
        eager.reset_frames(&frames, Some(821)).unwrap();
        let tol = if dt == DType::F32 { 2e-4 } else { 5e-3 };
        for toggle in [false, true] {
            planned.set_sample_config(base.with_antithetic_mean(toggle)).unwrap();
            eager.set_sample_config(base.with_antithetic_mean(toggle)).unwrap();
            let start = planned.plan_replays();
            for a in disc_acts(&[1, 0, 2]) {
                close(&planned.step(&a).unwrap().frame, &eager.step(&a).unwrap().frame, tol, "paired");
            }
            assert_eq!(planned.plan_replays(), start + 1, "{:?}", planned.plan_refusal());
        }
    }
}
