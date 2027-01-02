//! Tests for Split-MeanFlow (`meanflow_weight`, `split_meanflow_target`) and the 2nd-order
//! variable-step Adams-Bashforth / UniPC-2 multi-step ODE solver (`OdeSolver::UniPc2`).

use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::world::Action;
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, OdeSolver, SampleConfig, TimeSchedule, WorldTrainConfig,
    sample_next_frame_from_noise, split_meanflow_target,
};

use super::common::{
    FnWorldModel, LinearVelSpy, assert_all_err, assert_all_finite, assert_close, assert_finite_diff_1d,
    assert_serde_roundtrip, assert_trainer_smoke, bits, clone_flow_model, euler, f32s, flow_clean, flow_obj,
    flow_raw, gpu, gpu_f16, perturb_layers, rollout_e, synth_disc_dataset, t_f32, t_u32, tiny_cfg,
    tiny_train_cfg, vel_only, verify_bit_exact_resume,
};

#[test]
fn meanflow_config_algebraic_identity_grad_check_straightening_and_resume() {
    let df = FlowObjectiveConfig::default();
    assert!(!serde_json::to_string(&df).unwrap().contains("meanflow_"));
    assert_serde_roundtrip(&df.clone().with_meanflow(0.25, 0.75, 0.2));
    assert_all_err([-0.01, f32::NAN], |b| df.clone().with_meanflow_weight(b).validate());
    assert_all_err([0.0, 1.01], |b| df.clone().with_meanflow_batch_fraction(b).validate());
    assert_all_err([0.0, 0.51], |b| df.clone().with_meanflow_split_ratio(b).validate());

    let tgt = split_meanflow_target(
        &t_f32(&[2.0, 4.0, -1.0, 3.0], [2, 1, 1, 2]),
        &t_f32(&[6.0, 0.0, 3.0, -5.0], [2, 1, 1, 2]),
        &t_f32(&[0.0, 0.1], [2]),
        &t_f32(&[0.25, 0.65], [2]),
        &t_f32(&[1.0, 0.9], [2]),
    )
    .unwrap();
    assert!(!tgt.requires_grad());
    assert_close(&tgt, &t_f32(&[5.0, 1.0, 0.25, 0.5], [2, 1, 1, 2]), 1e-6, 1e-6, "split_meanflow_target");

    // Zero-weight bit-exact parity + zero extra RNG draws.
    let model = flow_raw(tiny_cfg(16, 2, 3), 11);
    let (x1_16, ctx_16, act_16) = (
        Tensor::randn([4, 3, 16, 16], 0.0, 0.5, &mut Rng::seed(12)),
        Tensor::randn([4, 6, 16, 16], 0.0, 0.5, &mut Rng::seed(13)),
        t_u32(&[0, 1, 2, 1, 0, 2, 1, 0], [4, 2]),
    );
    let (mut ra, mut rb) = (Rng::seed(99), Rng::seed(99));
    let la =
        flow_obj(df.clone()).compute_loss(&model, &x1_16, &ctx_16, &act_16, None, None, &mut ra).unwrap();
    let lb = flow_obj(df.with_meanflow(0.0, 0.5, 0.25))
        .compute_loss_with_teacher(&model, Some(&model), &x1_16, &ctx_16, &act_16, None, None, &mut rb)
        .unwrap();
    assert_eq!(
        (la.meanflow, lb.meanflow, la.total_value.to_bits(), ra.next_u64()),
        (0.0, 0.0, lb.total_value.to_bits(), rb.next_u64())
    );

    // Spy teacher/student call contract + zero loss on straight flow.
    let spy_cfg = tiny_cfg(8, 1, 2);
    let base_flow = flow_clean(true);
    let const_m = LinearVelSpy::affine(&spy_cfg, Tensor::full([1, 3, 1, 1], 0.75).requires_grad_(), None);
    let (x1, ctx, act) = (
        Tensor::randn([4, 3, 8, 8], 0.0, 0.4, &mut Rng::seed(21)),
        Tensor::randn([4, 3, 8, 8], 0.0, 0.4, &mut Rng::seed(22)),
        t_u32(&[0, 1, 0, 1], [4]),
    );
    let fl = flow_obj(flow_clean(false).with_meanflow(1.0, 0.5, 0.25))
        .compute_loss(&const_m, &x1, &ctx, &act, None, None, &mut Rng::seed(23))
        .unwrap();
    let calls = const_m.calls.lock().unwrap();
    assert!(
        fl.meanflow < 1e-10
            && calls.iter().map(|c| (c.batch, c.grad)).collect::<Vec<_>>()
                == [(4, true), (2, false), (2, false), (2, true)]
    );

    // Finite-difference grad_check on curved Split-MeanFlow loss + 1-step straightening.
    let teacher = LinearVelSpy::affine(
        &spy_cfg,
        t_f32(&[0.2, -0.3, 0.5], [1, 3, 1, 1]),
        Some(t_f32(&[1.2, -0.8, 0.9], [1, 3, 1, 1])),
    );
    let student = LinearVelSpy::affine(
        &spy_cfg,
        t_f32(&[0.1, -0.1, 0.2], [1, 3, 1, 1]).requires_grad_(),
        Some(t_f32(&[0.7, -0.5, 0.4], [1, 3, 1, 1]).requires_grad_()),
    );
    let obj_fd = flow_obj(base_flow.clone().with_meanflow(0.75, 1.0, 0.25));
    let fl_fd = obj_fd
        .compute_loss_with_teacher(&student, Some(&teacher), &x1, &ctx, &act, None, None, &mut Rng::seed(77))
        .unwrap();
    assert!(fl_fd.meanflow > 1e-4);
    let grads = fl_fd.total.backward().unwrap();
    let sb = student.b.as_ref().unwrap();
    for (label, param, is_a) in [("a", &student.a, true), ("b", sb, false)] {
        assert_finite_diff_1d(
            &f32s(param),
            &f32s(grads.get(param).unwrap()),
            1e-3,
            3e-3,
            2e-2,
            0,
            label,
            |v| {
                let tv = Tensor::from_vec(v, [1, 3, 1, 1]).unwrap();
                let s_alt = LinearVelSpy::affine(
                    &spy_cfg,
                    if is_a { tv.clone() } else { student.a.detach() },
                    Some(if is_a { sb.detach() } else { tv }),
                );
                obj_fd
                    .compute_loss_with_teacher(
                        &s_alt,
                        Some(&teacher),
                        &x1,
                        &ctx,
                        &act,
                        None,
                        None,
                        &mut Rng::seed(77),
                    )
                    .unwrap()
                    .total_value
            },
        );
    }

    let student_distill = LinearVelSpy::affine(
        &spy_cfg,
        t_f32(&[0.2, -0.3, 0.5], [1, 3, 1, 1]).requires_grad_(),
        Some(t_f32(&[1.2, -0.8, 0.9], [1, 3, 1, 1]).requires_grad_()),
    );
    let (z0_e, ctx_e, act_e) = (Tensor::zeros([1, 3, 8, 8]), Tensor::zeros([1, 3, 8, 8]), t_u32(&[0], [1]));
    let teacher_fine = sample_next_frame_from_noise(
        &teacher,
        &ctx_e,
        &act_e,
        &z0_e,
        &SampleConfig::new(OdeSolver::Midpoint, 16),
    )
    .unwrap()
    .raw_frame;
    let student_err = || {
        sample_next_frame_from_noise(&student_distill, &ctx_e, &act_e, &z0_e, &euler(1))
            .unwrap()
            .raw_frame
            .sub(&teacher_fine)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .item::<f32>()
            .unwrap()
    };
    let err_before = student_err();
    let mut opt =
        AdamW::new(StandardGroups::from_module(&student_distill).into_groups(0.08, 0.9, 0.0)).unwrap();
    let (mut trng, obj_distill) = (
        Rng::seed(303),
        flow_obj(FlowObjectiveConfig { t_zero_prob: 0.0, ..base_flow }.with_meanflow(4.0, 1.0, 0.25)),
    );
    for (t_opt, factor) in [(Some(&teacher), 0.5f32), (None, 0.15)] {
        for _ in 0..80 {
            let l = obj_distill
                .compute_loss_with_teacher(
                    &student_distill,
                    t_opt,
                    &teacher_fine,
                    &ctx_e,
                    &act_e,
                    None,
                    None,
                    &mut trng,
                )
                .unwrap();
            opt.step(&l.total.backward().unwrap()).unwrap();
        }
        assert!(student_err() < err_before * factor);
    }

    let dir = TestDir::new("world-meanflow-resume");
    let ds = synth_disc_dataset(16, &[5, 6, 7], false);
    let mut train_cfg = tiny_train_cfg(16, 2, 3, 2);
    train_cfg.flow = train_cfg.flow.with_meanflow(0.3, 0.5, 0.25);
    verify_bit_exact_resume(&dir, train_cfg.clone(), ds.clone(), None);
    if let Some(dev) = gpu_f16() {
        assert_trainer_smoke(WorldTrainConfig { device: dev, amp: true, epochs: 1, ..train_cfg }, ds, None);
    }
}

#[test]
fn unipc2_analytical_second_order_convergence_and_gpu_parity() {
    let (cfg, z0, ctx, act) =
        (tiny_cfg(8, 1, 2), Tensor::full([1, 3, 8, 8], 1.0), Tensor::zeros([1, 3, 8, 8]), t_u32(&[0], [1]));
    let exact = (0.5f64 + 0.4 * 2.0f64.sin()).exp();
    let run = |solver: OdeSolver, schedule: TimeSchedule, steps: usize| -> (f64, usize) {
        let evals = Arc::new(Mutex::new(0usize));
        let counter = evals.clone();
        let m = FnWorldModel::new(cfg.clone(), move |x, _, t, _, _| {
            *counter.lock().unwrap() += 1;
            let tv = f32s(t)[0];
            Ok(vel_only(x.mul_scalar(tv + 0.8 * (2.0 * tv).cos())?))
        });
        let sc =
            SampleConfig { clamp_output: false, ..SampleConfig::new(solver, steps).with_schedule(schedule) };
        let out = sample_next_frame_from_noise(&m, &ctx, &act, &z0, &sc).unwrap();
        ((f64::from(f32s(&out.raw_frame)[0]) - exact).abs(), *evals.lock().unwrap())
    };

    let ((e1, nfe_e1), (u1, nfe_u1)) =
        (run(OdeSolver::Euler, TimeSchedule::Uniform, 1), run(OdeSolver::UniPc2, TimeSchedule::Uniform, 1));
    assert!((nfe_e1, nfe_u1) == (1, 1) && (e1 - u1).abs() < 1e-6);

    for (name, sched) in [
        ("uniform", TimeSchedule::Uniform),
        ("shifted", TimeSchedule::Shifted(2.5)),
        ("cosine", TimeSchedule::Cosine),
    ] {
        let (mut ee, mut ue) = (Vec::new(), Vec::new());
        for &n in &[4usize, 8, 16, 32, 64] {
            let ((e, en), (u, un)) = (run(OdeSolver::Euler, sched, n), run(OdeSolver::UniPc2, sched, n));
            assert_eq!((en, un), (n, n), "{name}");
            ee.push(e);
            ue.push(u);
        }
        assert!(
            (1.85..2.25).contains(&(ee[3] / ee[4])) && (ue[3] / ue[4]) > 3.6 && ue[4] < ee[4] * 0.15,
            "{name}"
        );
    }

    for alias in ["\"unipc2\"", "\"unipc\"", "\"ab2\""] {
        assert_eq!(serde_json::from_str::<OdeSolver>(alias).unwrap(), OdeSolver::UniPc2);
    }
    assert!(
        OdeSolver::UniPc2.to_api() == folo_api::WorldOdeSolver::UniPc2
            && [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun]
                .iter()
                .all(|o| OdeSolver::UniPc2.plan_tag() != o.plan_tag())
    );
    assert!(run(OdeSolver::UniPc2, TimeSchedule::Shifted(1e-39), 2).0.is_finite());

    let mut rng = Rng::seed(808);
    let cpu_m = flow_raw(tiny_cfg(32, 2, 4).with_reward_done(true), 81);
    perturb_layers(&cpu_m, 808, 0.15, &["out_conv.", "film.proj."]);
    let sc_cfg = SampleConfig::new(OdeSolver::UniPc2, 3)
        .with_schedule(TimeSchedule::Cosine)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.7);
    let mut ce = rollout_e(clone_flow_model(&cpu_m, Device::Cpu), sc_cfg, 55);
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    ce.reset_tensor(init_ctx.clone(), Some(55)).unwrap();
    assert_all_finite(&ce.step(&Action::Discrete(1)).unwrap().frame, "unipc2");
    assert_all_finite(
        &ce.step_with_config(
            &Action::Discrete(2),
            &SampleConfig::new(OdeSolver::UniPc2, 2).with_antithetic_mean(true),
        )
        .unwrap()
        .frame,
        "unipc2 anti",
    );

    let Some(dev) = gpu() else { return };
    let mut ge = rollout_e(clone_flow_model(&cpu_m, dev), sc_cfg, 55);
    ce.reset_tensor(init_ctx.clone(), Some(55)).unwrap();
    ge.reset_tensor(init_ctx, Some(55)).unwrap();
    for a in [1u32, 2, 3, 0] {
        assert_close(
            &ge.step(&Action::Discrete(a)).unwrap().frame,
            &ce.step(&Action::Discrete(a)).unwrap().frame,
            5e-3,
            5e-3,
            "gpu unipc2",
        );
    }
    assert!(
        ge.plan_replays() >= 2
            && bits(&ge.step_with_config(&Action::Discrete(1), &euler(3)).unwrap().frame)
                != bits(
                    &ge.step_with_config(&Action::Discrete(1), &SampleConfig::new(OdeSolver::UniPc2, 3))
                        .unwrap()
                        .frame
                )
    );
}
