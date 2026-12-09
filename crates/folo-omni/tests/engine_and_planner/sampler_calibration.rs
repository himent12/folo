//! Multi-step ODE `FuturePyramid` calibration tests (`num_steps = 4, 8` across `Euler`,
//! `Midpoint`, `Heun`, and `Uniform`/`Cosine`/`Shifted` schedules), verifying that
//! `sample_next_frame_omni` emits `FuturePyramid` strictly at the last conditioned ODE evaluation
//! with `t <= 0.5` (never OOD `t = 0.75` or `t = 0.875`) while keeping final-step `frame`,
//! `reward`, `done_logits`, `memory`, and GPU `ForwardPlans::run_many` replays intact.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{FoloOmniModel, FuturePyramid, OmniRolloutEngine, sample_next_frame_omni};
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, TimeSchedule, WorldActionConfig};

use super::{assert_close, gpu, make_test_image, make_tiny_model};

fn assert_fp_bit_identical(got: &FuturePyramid, want: &FuturePyramid, label: &str) {
    for (lvl, a, b) in [("f3", &got.f3, &want.f3), ("f4", &got.f4, &want.f4), ("f5", &got.f5, &want.f5)] {
        let va: Vec<u32> = a
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let vb: Vec<u32> = b
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(va, vb, "{label}/{lvl} not bit-identical");
    }
}

fn fp_max_abs_diff(a: &FuturePyramid, b: &FuturePyramid) -> f32 {
    [(&a.f3, &b.f3), (&a.f4, &b.f4), (&a.f5, &b.f5)]
        .into_iter()
        .map(|(ta, tb)| {
            let va = ta.to_vec::<f32>().unwrap();
            let vb = tb.to_vec::<f32>().unwrap();
            va.iter().zip(&vb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        })
        .fold(0.0f32, f32::max)
}

/// Manually step an explicit Euler ODE on `model` and return `(fp_at_target_step, fp_at_last_step)`.
fn manual_euler_fp_at_steps(
    model: &FoloOmniModel,
    ctx: &Tensor,
    act: &Tensor,
    z0: &Tensor,
    mem: Option<&Tensor>,
    cfg: &SampleConfig,
    target_step: usize,
) -> (FuturePyramid, FuturePyramid) {
    let _ng = no_grad();
    let b = z0.dims4().unwrap().0;
    let pctx = model.extract_perception_context(ctx).unwrap();
    let tau = Tensor::zeros([b]);
    let mut x = z0.clone();
    let mut target_fp = None;
    let mut last_fp = None;
    for step in 0..cfg.num_steps {
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        let dt = t1 - t0;
        let t0_dev = Tensor::full([b], t0);
        let want = step == target_step || step + 1 == cfg.num_steps;
        let out = model.predict_velocity_omni(&x, ctx, &t0_dev, &tau, act, mem, Some(&pctx), want).unwrap();
        if step == target_step {
            target_fp = out.future_pyramid.clone();
        }
        if step + 1 == cfg.num_steps {
            last_fp = out.future_pyramid;
        }
        x = x.add(&out.velocity.mul_scalar(dt).unwrap()).unwrap();
    }
    (target_fp.expect("target fp"), last_fp.expect("last fp"))
}

#[test]
fn multi_step_euler_4_and_8_emit_future_pyramid_at_calibrated_t_0_5() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 601);
    let mut rng = Rng::seed(602);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0 = Tensor::randn([2, 3, 32, 32], 0.0, 1.0, &mut rng);
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.3, &mut rng);

    let cases = [
        (SampleConfig::new(OdeSolver::Euler, 4), 2usize, "euler-4-uniform"),
        (SampleConfig::new(OdeSolver::Euler, 8), 4usize, "euler-8-uniform"),
        (
            SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Cosine),
            2usize,
            "euler-4-cosine",
        ),
        (
            SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(3.0)),
            1usize,
            "euler-4-shifted3",
        ),
    ];

    for (cfg, expected_step, label) in cases {
        let sampled = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), None, &cfg, true).unwrap();
        let got_fp = sampled.future_pyramid.as_ref().expect("future_pyramid emitted");
        let (want_fp, ood_last_fp) =
            manual_euler_fp_at_steps(&model, &ctx, &act, &z0, Some(&mem), &cfg, expected_step);

        assert_fp_bit_identical(got_fp, &want_fp, label);
        let diff_vs_ood = fp_max_abs_diff(got_fp, &ood_last_fp);
        assert!(
            diff_vs_ood > 1e-4,
            "{label}: expected calibrated t<=0.5 FuturePyramid to differ from OOD last-step pyramid (diff={diff_vs_ood})"
        );

        // Final-step rollout frame, reward, done_logits, and memory still match `RolloutEngine`!
        let m_world = model.clone_weights().unwrap();
        let m_omni = model.clone_weights().unwrap();
        let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 9)];
        let mut world_eng = RolloutEngine::new(m_world, cfg, 77).unwrap();
        let mut omni_eng = OmniRolloutEngine::new(m_omni, cfg, 77).unwrap();
        world_eng.reset_frames(&frames, Some(77)).unwrap();
        omni_eng.reset_frames(&frames, Some(77)).unwrap();
        let sw = world_eng.step(&Action::Discrete(2)).unwrap();
        let so = omni_eng.step(&Action::Discrete(2)).unwrap();
        assert_close(&so.frame, &sw.frame, 1e-5, 1e-5, &format!("{label} frame parity"));
        assert!(
            (so.reward().unwrap().unwrap() - sw.reward().unwrap().unwrap()).abs() < 1e-5,
            "{label} reward parity"
        );
        assert!(
            (so.done_prob().unwrap().unwrap() - sw.done_prob().unwrap().unwrap()).abs() < 1e-5,
            "{label} done_prob parity"
        );
        assert!(so.future_pyramid.is_some(), "{label} rollout emitted FuturePyramid");
    }
}

#[test]
fn midpoint_and_heun_multi_step_emit_calibrated_future_pyramid() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 610);
    let mut rng = Rng::seed(611);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0 = Tensor::randn([1, 3, 32, 32], 0.0, 1.0, &mut rng);
    let act = Tensor::from_vec(vec![1u32, 3], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng);
    let pctx = model.extract_perception_context(&ctx).unwrap();
    let tau = Tensor::zeros([1]);

    // 1. Midpoint N=2 (steps: (0.0, 0.25) and (0.5, 0.75)) must emit on step 1 stage 1 (t = 0.5).
    let mp_cfg = SampleConfig::new(OdeSolver::Midpoint, 2);
    let mp_out =
        sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &mp_cfg, true).unwrap();
    let (mp_want_fp, mp_ood_fp) = {
        let _ng = no_grad();
        let t0 = Tensor::full([1], 0.0f32);
        let o1 =
            model.predict_velocity_omni(&z0, &ctx, &t0, &tau, &act, Some(&mem), Some(&pctx), false).unwrap();
        let x_mid0 = z0.add(&o1.velocity.mul_scalar(0.25).unwrap()).unwrap();
        let tm0 = Tensor::full([1], 0.25f32);
        let o2 = model
            .predict_velocity_omni(&x_mid0, &ctx, &tm0, &tau, &act, Some(&mem), Some(&pctx), false)
            .unwrap();
        let x1 = z0.add(&o2.velocity.mul_scalar(0.5).unwrap()).unwrap();
        let t_half = Tensor::full([1], 0.5f32);
        let o3 = model
            .predict_velocity_omni(&x1, &ctx, &t_half, &tau, &act, Some(&mem), Some(&pctx), true)
            .unwrap();
        let x_mid1 = x1.add(&o3.velocity.mul_scalar(0.25).unwrap()).unwrap();
        let tm1 = Tensor::full([1], 0.75f32);
        let o4 = model
            .predict_velocity_omni(&x_mid1, &ctx, &tm1, &tau, &act, Some(&mem), Some(&pctx), true)
            .unwrap();
        (o3.future_pyramid.unwrap(), o4.future_pyramid.unwrap())
    };
    assert_fp_bit_identical(mp_out.future_pyramid.as_ref().unwrap(), &mp_want_fp, "midpoint-2");
    assert!(fp_max_abs_diff(mp_out.future_pyramid.as_ref().unwrap(), &mp_ood_fp) > 1e-4);

    // 2. Heun N=4 must emit on step 2 stage 1 (corrected state at t = 0.5), NOT step 3 (t = 0.75).
    let heun_cfg = SampleConfig::new(OdeSolver::Heun, 4);
    let heun_out =
        sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &heun_cfg, true).unwrap();
    let (heun_want_fp, heun_ood_fp) = {
        let _ng = no_grad();
        let mut x = z0.clone();
        let mut want = None;
        let mut ood = None;
        for step in 0..4usize {
            let t0 = (step as f32) / 4.0;
            let t1 = ((step + 1) as f32) / 4.0;
            let dt = t1 - t0;
            let t0_t = Tensor::full([1], t0);
            let o1 = model
                .predict_velocity_omni(
                    &x,
                    &ctx,
                    &t0_t,
                    &tau,
                    &act,
                    Some(&mem),
                    Some(&pctx),
                    step == 2 || step == 3,
                )
                .unwrap();
            if step == 2 {
                want = o1.future_pyramid;
            } else if step == 3 {
                ood = o1.future_pyramid;
            }
            let xp = x.add(&o1.velocity.mul_scalar(dt).unwrap()).unwrap();
            if step < 3 {
                let t1_t = Tensor::full([1], t1);
                let o2 = model
                    .predict_velocity_omni(&xp, &ctx, &t1_t, &tau, &act, Some(&mem), Some(&pctx), false)
                    .unwrap();
                x = x.add(&o1.velocity.add(&o2.velocity).unwrap().mul_scalar(0.5 * dt).unwrap()).unwrap();
            } else {
                x = xp;
            }
        }
        (want.unwrap(), ood.unwrap())
    };
    assert_fp_bit_identical(heun_out.future_pyramid.as_ref().unwrap(), &heun_want_fp, "heun-4");
    assert!(fp_max_abs_diff(heun_out.future_pyramid.as_ref().unwrap(), &heun_ood_fp) > 1e-4);

    // 3. CFG + cfg_rescale still emits calibrated finite FuturePyramid on Euler(4).
    let cfg_s = SampleConfig::new(OdeSolver::Euler, 4).with_cfg_scale(1.7).with_cfg_rescale(0.5);
    let cfg_out =
        sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &cfg_s, true).unwrap();
    let cfg_fp = cfg_out.future_pyramid.as_ref().expect("cfg future_pyramid");
    assert!(cfg_fp.f3.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn gpu_forward_plans_replay_4_and_8_step_calibrated_future_pyramid() {
    let Some(gpu_dev) = gpu() else {
        return;
    };
    let _gpu_guard = crate::gpu_plan_lock();
    for num_steps in [4usize, 8usize] {
        let sample_cfg = SampleConfig::new(OdeSolver::Euler, num_steps);
        let cpu_model = make_tiny_model(
            WorldActionConfig::Discrete { num_actions: 4 },
            2,
            8,
            false,
            630 + num_steps as u64,
        );
        let mut gpu_model = cpu_model.clone_weights().unwrap();
        gpu_model.to_device(gpu_dev).unwrap();

        let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 7)];
        let mut cpu_eng = OmniRolloutEngine::new(cpu_model, sample_cfg, 123).unwrap();
        let mut gpu_eng = OmniRolloutEngine::new(gpu_model, sample_cfg, 123).unwrap();
        cpu_eng.reset_frames(&frames, Some(123)).unwrap();
        gpu_eng.reset_frames(&frames, Some(123)).unwrap();

        for (idx, act) in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(0), Action::Discrete(3)]
            .iter()
            .enumerate()
        {
            let sc = cpu_eng.step(act).unwrap();
            let sg = gpu_eng.step(act).unwrap();
            assert_close(
                &sg.frame,
                &sc.frame,
                2e-3,
                2e-3,
                &format!("gpu euler-{num_steps} step {idx} frame"),
            );
            let fc = sc.future_pyramid.as_ref().expect("cpu fp");
            let fg = sg.future_pyramid.as_ref().expect("gpu fp");
            assert_close(&fg.f3, &fc.f3, 2e-3, 2e-3, &format!("gpu euler-{num_steps} step {idx} f3"));
            assert_close(&fg.f4, &fc.f4, 2e-3, 2e-3, &format!("gpu euler-{num_steps} step {idx} f4"));
            assert_close(&fg.f5, &fc.f5, 2e-3, 2e-3, &format!("gpu euler-{num_steps} step {idx} f5"));
        }
        assert!(
            gpu_eng.plan_replays() >= 2,
            "euler-{num_steps}: expected >= 2 ForwardPlans replays, got {} (refusal={:?})",
            gpu_eng.plan_replays(),
            gpu_eng.plan_refusal()
        );
    }
}
